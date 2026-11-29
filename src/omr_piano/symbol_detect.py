"""Scale-normalized classical CV detectors and geometry helpers.

Provides smart staff-line removal (preserving touching noteheads and stems),
solid/hollow notehead detection, per-system grand-staff barline detection,
pitch/measure assignment, augmentation dots, and CV fallback accidentals.
"""

import cv2
import numpy as np

from .staff_detect import detect_staff_systems


NOTE_LETTERS = ['C', 'D', 'E', 'F', 'G', 'A', 'B']


def smart_remove_staff_lines(binary, staves, Sp):
    """Erase bare staff-line segments while keeping pixels with ink directly above/below."""
    H, W = binary.shape
    m = binary.copy()
    r = max(1, int(round(0.09 * Sp)))
    x_dilate = np.ones((1, 3), np.uint8)
    for s in staves:
        for y in s['lines']:
            yc = int(round(y))
            y0, y1 = max(0, yc - r), min(H, yc + r + 1)
            if y0 > 0:
                ab_row = (binary[max(0, y0 - 2):y0, :].max(axis=0, keepdims=True) > 0).astype(np.uint8)
                above = cv2.dilate(ab_row, x_dilate)[0] > 0
            else:
                above = np.zeros(W, dtype=bool)
            if y1 < H:
                bl_row = (binary[y1:min(H, y1 + 2), :].max(axis=0, keepdims=True) > 0).astype(np.uint8)
                below = cv2.dilate(bl_row, x_dilate)[0] > 0
            else:
                below = np.zeros(W, dtype=bool)
            m[y0:y1, ~(above | below)] = 0
    return m


def _detect_solid(masked_smart, Sp):
    ax = max(2, int(round(0.34 * Sp)))
    ay = max(2, int(round(0.30 * Sp)))
    ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ax + 1, 2 * ay + 1))
    opened = cv2.morphologyEx(masked_smart, cv2.MORPH_OPEN, ek)
    nl, _, st, cen = cv2.connectedComponentsWithStats(opened, connectivity=8)
    result = []
    for i in range(1, nl):
        x, y, w, h, area = st[i]
        if (0.55 * Sp <= w <= 1.75 * Sp and
                0.45 * Sp <= h <= 1.35 * Sp and
                area >= 0.35 * w * h):
            cx, cy = float(cen[i][0]), float(cen[i][1])
            result.append(dict(
                cx=cx, cy=cy,
                x1=float(x), y1=float(y),
                x2=float(x + w), y2=float(y + h),
                type='solid',
            ))
    return result


def _detect_hollow(binary, masked_smart, staves, Sp):
    """Detect hollow (half/whole) noteheads via two-pass interior hole contours."""
    ck = max(3, int(round(0.20 * Sp)))
    closed_m = cv2.morphologyEx(
        masked_smart, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (ck, ck)),
    )

    holes = []
    for src_img in (closed_m, binary):
        cnts, hier = cv2.findContours(src_img, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hier is None:
            continue
        for i, c in enumerate(cnts):
            if hier[0][i][3] == -1:
                continue
            x, y, w, h = cv2.boundingRect(c)
            area = cv2.contourArea(c)
            if not (0.70 * Sp <= w <= 1.50 * Sp and
                    0.30 * Sp <= h <= 1.15 * Sp and
                    w >= 0.95 * h and
                    area >= 0.14 * Sp * Sp and
                    area / (w * h + 1e-6) >= 0.40):
                continue
            cx, cy = x + w / 2.0, y + h / 2.0
            matched_staff = next(
                (s for s in staves if s['y_top'] - 1.8 * Sp <= cy <= s['y_bot'] + 1.8 * Sp),
                None,
            )
            if matched_staff is None:
                continue
            x_left = matched_staff.get('x_left', 0)
            if cx < x_left + 8.0 * Sp and w < 0.85 * Sp and h < 0.65 * Sp:
                continue
            if not any(abs(cx - d['cx']) < 0.65 * Sp and abs(cy - d['cy']) < 0.55 * Sp for d in holes):
                pad_x, pad_y = 0.18 * Sp, 0.15 * Sp
                holes.append(dict(
                    cx=float(cx), cy=float(cy),
                    x1=float(x - pad_x), y1=float(y - pad_y),
                    x2=float(x + w + pad_x), y2=float(y + h + pad_y),
                    type='hollow',
                ))
    return holes


def filter_header_fp(notes, staves, Sp, exclude_boxes=None):
    """Filter false-positive noteheads in clef headers, off-staff text regions, or known symbols."""
    if not staves:
        return notes
    centers = [(s['y_top'] + s['y_bot']) / 2.0 for s in staves]
    out = []
    for n in notes:
        si = int(np.argmin([abs(n['cy'] - c) for c in centers]))
        s = staves[si]
        x_left = s.get('x_left', 0)
        if n['cx'] < x_left + 3.4 * Sp:
            continue
        dy_staff = max(0.0, s['y_top'] - n['cy'], n['cy'] - s['y_bot'])
        if dy_staff > 4.8 * Sp:
            continue
        if n.get('type') == 'hollow' and dy_staff > 1.8 * Sp and n.get('conf') is not None and n['conf'] < 0.78:
            continue
        if exclude_boxes:
            if any(b['x1'] - 0.1 * Sp <= n['cx'] <= b['x2'] + 0.1 * Sp and
                   b['y1'] - 0.1 * Sp <= n['cy'] <= b['y2'] + 0.1 * Sp
                   for b in exclude_boxes):
                continue
        out.append(n)
    return out


def detect_barlines_per_system(binary, staves, Sp):
    """Return {system_id: [x1, x2, ...]} of interior barlines per system.

    Requires high per-staff vertical ink coverage and, for grand-staff systems with
    connected framing barlines, continuous vertical connectivity across inter-staff gaps
    to reject aligned stems and key-signature accidentals.
    """
    if not staves:
        return {}
    H, W = binary.shape
    kh = max(10, int(round(2.8 * Sp)))
    vert = cv2.morphologyEx(binary, cv2.MORPH_OPEN,
                            cv2.getStructuringElement(cv2.MORPH_RECT, (1, kh)))

    by_sys = {}
    for s in staves:
        by_sys.setdefault(s.get('system', 0), []).append(s)

    merge_gap = max(3, int(round(0.8 * Sp)))
    result = {}
    for sid, ss in sorted(by_sys.items()):
        ss_sorted = sorted(ss, key=lambda s: s['y_top'])
        per_staff_cov = []
        for s in ss_sorted:
            y0 = max(0, int(s['y_top'] + 1))
            y1 = min(H, int(s['y_bot']))
            if y1 > y0:
                per_staff_cov.append((vert[y0:y1, :] > 0).mean(axis=0))
        if not per_staff_cov:
            result[sid] = []
            continue

        min_cov = np.min(np.vstack(per_staff_cov), axis=0)
        thresh = 0.85 if len(ss_sorted) >= 2 else 0.88
        cand_mask = min_cov >= thresh

        x_left = min(s.get('x_left', 0) for s in ss_sorted)
        x_right = max(s.get('x_right', W) for s in ss_sorted)
        if len(ss_sorted) >= 2:
            gap_masks = []
            for k_s in range(len(ss_sorted) - 1):
                ga = max(0, int(round(ss_sorted[k_s]['y_bot'] + 2)))
                gb = min(H, int(round(ss_sorted[k_s + 1]['y_top'] - 1)))
                if gb - ga >= max(4, int(round(0.5 * Sp))):
                    gap_row = (binary[ga:gb, :] > 0).mean(axis=0)
                    gap_row_w = np.maximum.reduce([
                        gap_row,
                        np.r_[0.0, gap_row[:-1]],
                        np.r_[gap_row[1:], 0.0],
                    ])
                    gap_masks.append(gap_row_w)
            if gap_masks:
                min_gap_cov = np.min(np.vstack(gap_masks), axis=0)
                xa = max(0, int(round(x_left - 0.8 * Sp)))
                xb = min(W, int(round(x_left + 1.5 * Sp)))
                has_connected = (xb > xa) and float(min_gap_cov[xa:xb].max()) >= 0.72
                if has_connected:
                    cand_mask = cand_mask & (min_gap_cov >= 0.72)

        cand = np.where(cand_mask)[0]
        bars = []
        if len(cand):
            cur = [int(cand[0])]
            for c in cand[1:]:
                if c - cur[-1] <= merge_gap:
                    cur.append(int(c))
                else:
                    bars.append(int(np.mean(cur)))
                    cur = [int(c)]
            bars.append(int(np.mean(cur)))

        result[sid] = [x for x in bars if x_left + 1.8 * Sp < x < x_right - 1.5 * Sp]
    return result


def _step_to_note(step, clef):
    """Convert diatonic step relative to bottom staff line (0=E4 in G clef, G2 in F clef)."""
    if clef == 'G':
        ref_note, ref_octave = 'E', 4
    else:
        ref_note, ref_octave = 'G', 2
    ref_idx = NOTE_LETTERS.index(ref_note) + ref_octave * 7
    idx = ref_idx + step
    return f'{NOTE_LETTERS[idx % 7]}{idx // 7}'


def assign_pitch_measure(notes, staves, barlines, Sp, clefs_by_staff=None):
    """Assign staff index, system index, clef, diatonic step, pitch string, and measure."""
    if not staves:
        return notes
    centers = [(s['y_top'] + s['y_bot']) / 2.0 for s in staves]
    for n in notes:
        si = int(np.argmin([abs(n['cy'] - c) for c in centers]))
        s = staves[si]
        Sp_s = s['sp']
        sid = s.get('system', si // 2)
        if clefs_by_staff and si in clefs_by_staff:
            clef = clefs_by_staff[si]
        else:
            clef = 'G' if si % 2 == 0 else 'F'
        step = int(round((s['lines'][-1] - n['cy']) / (Sp_s / 2.0)))
        n['staff'] = si
        n['system'] = sid
        n['clef'] = clef
        n['step'] = step
        n['note'] = _step_to_note(step, clef)
        sys_bars = sorted(barlines.get(sid, [])) if isinstance(barlines, dict) else sorted(barlines)
        n['measure_in_system'] = sum(1 for x in sys_bars if x < n['cx'])
    return notes


def detect_dots(masked_smart, notes, Sp):
    """Attach isolated augmentation dots located immediately right of detected noteheads."""
    nl, _, st, cen = cv2.connectedComponentsWithStats(masked_smart, connectivity=8)
    dot_cands = []
    for i in range(1, nl):
        x, y, w, h, area = st[i]
        if (0.10 * Sp <= w <= 0.48 * Sp and
                0.10 * Sp <= h <= 0.48 * Sp and
                area >= 0.45 * w * h and
                0.60 < w / (h + 1e-6) < 1.65):
            dot_cands.append((float(cen[i][0]), float(cen[i][1])))

    for n in notes:
        n['dotted'] = False
    for dx, dy in dot_cands:
        cands = [n for n in notes
                 if 0.08 * Sp < dx - n['x2'] < 0.95 * Sp
                 and abs(dy - n['cy']) < 0.55 * Sp]
        if cands:
            nearest = min(cands, key=lambda n: dx - n['x2'])
            nearest['dotted'] = True
    return notes


def detect_accidentals_cv(masked_smart, notes, staves, Sp):
    """Detect sharps and naturals immediately left of noteheads as a CV fallback."""
    vk = max(3, int(round(0.18 * Sp)))
    closed = cv2.morphologyEx(masked_smart, cv2.MORPH_CLOSE, np.ones((vk, 1), np.uint8))
    nl, _, st, cen = cv2.connectedComponentsWithStats(closed, connectivity=8)
    cands = []
    for i in range(1, nl):
        x, y, w, h, area = st[i]
        if 1.4 * Sp <= h <= 3.5 * Sp and 0.35 * Sp <= w <= 1.4 * Sp and area > 0.25 * Sp * Sp:
            cands.append((x, y, w, h, float(cen[i][0]), float(cen[i][1])))

    for n in notes:
        if n.get('acc'):
            continue
        n['acc'] = None
        si = n.get('staff', 0)
        x_left = staves[si].get('x_left', 0) if staves and si < len(staves) else 0
        if n['cx'] < x_left + 4.0 * Sp:
            continue
        for x, y, w, h, cx_a, cy_a in cands:
            if cx_a < x_left + 5.5 * Sp:
                continue
            if 0.05 * Sp < n['x1'] - (x + w) < 2.2 * Sp and abs(cy_a - n['cy']) < 0.85 * Sp:
                n['acc'] = 'sharp' if w >= 0.82 * Sp else 'natural'
                break
    return notes


def detect_all(gray):
    """Run full pure-CV symbol detection on a grayscale sheet image."""
    staves = detect_staff_systems(gray)
    if not staves:
        return dict(staves=[], Sp=1.0, solid=[], hollow=[], notes=[], barlines={})

    Sp = float(np.median([s['sp'] for s in staves]))
    H, _ = gray.shape
    ymin = max(0, int(min(s['y_top'] for s in staves) - 4 * Sp))
    ymax = min(H, int(max(s['y_bot'] for s in staves) + 4 * Sp))

    _, binary_full = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    masked_smart = smart_remove_staff_lines(binary_full, staves, Sp)
    masked_roi = masked_smart.copy()
    masked_roi[:ymin, :] = 0
    masked_roi[ymax:, :] = 0
    binary_roi = binary_full.copy()
    binary_roi[:ymin, :] = 0
    binary_roi[ymax:, :] = 0

    solid = filter_header_fp(_detect_solid(masked_roi, Sp), staves, Sp)
    hollow = filter_header_fp(_detect_hollow(binary_roi, masked_roi, staves, Sp), staves, Sp)
    hollow_clean = [
        h for h in hollow
        if not any(abs(h['cx'] - s['cx']) < 0.65 * Sp and
                   abs(h['cy'] - s['cy']) < 0.65 * Sp for s in solid)
    ]

    barlines = detect_barlines_per_system(binary_full, staves, Sp)
    all_notes = assign_pitch_measure(solid + hollow_clean, staves, barlines, Sp)
    all_notes = detect_dots(masked_roi, all_notes, Sp)
    all_notes = detect_accidentals_cv(masked_roi, all_notes, staves, Sp)

    for n in all_notes:
        on_line = (n['step'] % 2 == 0)
        if n['type'] == 'solid':
            n['class'] = 'noteheadBlackOnLine' if on_line else 'noteheadBlackInSpace'
        else:
            n['class'] = 'noteheadHalfOnLine' if on_line else 'noteheadHalfInSpace'

    return dict(
        staves=staves,
        Sp=Sp,
        solid=solid,
        hollow=hollow_clean,
        notes=all_notes,
        barlines=barlines,
    )
