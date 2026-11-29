"""Sp-normalized rhythm inference from stems, beams (direct ink coverage), and flags."""

from collections import Counter, defaultdict

import cv2
import numpy as np

from .symbol_detect import smart_remove_staff_lines


def _run(bin_m, x, y0, direction, H, maxlen_sp, Sp, gap_tol_sp=0.25):
    maxlen = int(maxlen_sp * Sp)
    gap_tol = max(4, int(round(gap_tol_sp * Sp)))
    y, last, g, k = y0, y0, 0, 0
    while k < maxlen:
        y += direction
        k += 1
        if y < 0 or y >= H:
            break
        if bin_m[y, x] > 0:
            last = y
            g = 0
        else:
            g += 1
            if g > gap_tol:
                break
    return abs(last - y0)


def find_stems(notes, bin_stem, Sp):
    """Trace vertical stems along the left/right edges of each notehead."""
    H, W = bin_stem.shape
    min_stem = max(8, int(round(1.6 * Sp)))
    margin = max(3, int(round(0.22 * Sp)))
    for n in notes:
        cy = int(round(n['cy']))
        best = (-1,)
        x_r0 = max(0, int(round(n['x2'])) - margin)
        x_r1 = min(W, int(round(n['x2'])) + margin + 1)
        x_l0 = max(0, int(round(n['x1'])) - margin)
        x_l1 = min(W, int(round(n['x1'])) + margin + 1)
        for xs_range in (range(x_r0, x_r1), range(x_l0, x_l1)):
            for d in (-1, 1):
                runs = [(_run(bin_stem, x, cy, d, H, 14, Sp), x) for x in xs_range]
                if not runs:
                    continue
                m = max(r[0] for r in runs)
                if m > best[0]:
                    xs_good = [x for r, x in runs if r >= m - 2]
                    best = (m, d, float(np.mean(xs_good)))
        if best[0] < 0:
            n['srun'], n['sdir'], n['sx'] = 0, 1, n['cx']
        else:
            n['srun'], n['sdir'], n['sx'] = best
        n['stip'] = n['cy'] + n['sdir'] * n['srun']
        n['hasstem'] = n['srun'] >= min_stem
    return notes


def _cov_arr(xa, ya, xb, yb, direction, beam_idx, bin_m, unk, Sp, lo_sp=0.20, hi_sp=0.20):
    """Sample ink presence along the slant line linking two stem tips at beam level beam_idx."""
    if int(xb) - int(xa) <= 2:
        return []
    BEAM_HALF = max(2, int(round(0.24 * Sp)))
    BEAM_PITCH = max(4, int(round(0.74 * Sp)))
    band_half = max(1, int(round(0.08 * Sp)))
    off = BEAM_HALF + BEAM_PITCH * beam_idx
    lo = max(1, int(round(lo_sp * Sp)))
    hi = max(1, int(round(hi_sp * Sp)))
    xs = np.arange(int(xa) + lo, int(xb) - hi)
    if len(xs) == 0:
        return []
    out = []
    H, W = bin_m.shape
    denom = float(xb - xa)
    for x in xs:
        if x < 0 or x >= W:
            out.append(None)
            continue
        t = int(round(ya + (yb - ya) * (x - xa) / denom - direction * off))
        band_y0, band_y1 = max(0, t - band_half), min(H, t + band_half + 1)
        if band_y1 <= band_y0:
            out.append(None)
        elif unk[band_y0:band_y1, x].any():
            out.append(None)
        else:
            out.append(1 if bin_m[band_y0:band_y1, x].any() else 0)
    return out


def _frac(arr):
    v = [t for t in arr if t is not None]
    return (sum(v) / len(v)) if len(v) >= max(5, 0.3 * len(arr)) else None


def _lead(arr):
    c = 0
    for t in arr:
        if t == 0:
            break
        c += 1
    return c


def _flags_at(unit, bin_m, unk, Sp):
    """Count horizontal flag runs along vertical scanlines next to an unbeamed stem tip."""
    d = unit['sdir']
    best = 0
    H, W = bin_m.shape
    scan_range = max(10, int(round(2.6 * Sp)))
    gap_tol = max(2, int(round(0.12 * Sp)))
    min_run = max(2, int(round(0.09 * Sp)))
    dxs = [int(round(f * Sp)) for f in (0.24, 0.32, 0.42, 0.54, 0.66)]
    for dx in dxs:
        x = int(round(unit['sx'])) + dx
        if x < 0 or x >= W:
            continue
        runs = inrun = gap = 0
        for i in range(scan_range):
            y = int(round(unit['tip'])) - d * i
            if y < 0 or y >= H:
                break
            if bin_m[y, x] > 0 and not unk[y, x]:
                inrun += 1
                gap = 0
            else:
                gap += 1
                if gap > gap_tol and inrun:
                    runs += (inrun >= min_run)
                    inrun = 0
        runs += (inrun >= min_run)
        best = max(best, runs)
    return best


def _build_units(ns, Sp):
    """Group simultaneous noteheads into onset clusters and split multi-voice chords."""
    ns = sorted(ns, key=lambda n: n['cx'])
    clusters = []
    for n in ns:
        if not clusters:
            clusters.append([n])
            continue
        prev = clusters[-1][-1]
        same_x = (n['cx'] - prev['cx']) < 0.85 * Sp
        shared_stem = (
            (n['cx'] - prev['cx']) < 1.45 * Sp and
            n.get('hasstem') and prev.get('hasstem') and
            abs(n['sx'] - prev['sx']) < 0.45 * Sp
        )
        if same_x or shared_stem:
            clusters[-1].append(n)
        else:
            clusters.append([n])

    res = []
    for cl in clusters:
        rem = list(cl)
        cu = []
        while rem:
            main = max(rem, key=lambda n: n['srun'])
            grp = [main]
            for o in rem:
                if o is main:
                    continue
                close_x = abs(o['cx'] - main['cx']) < 0.85 * Sp
                same_stem_x = (o.get('hasstem') and main.get('hasstem') and
                               abs(o['sx'] - main['sx']) < 0.45 * Sp and
                               abs(o['cx'] - main['cx']) < 1.45 * Sp)
                if main['hasstem'] and (close_x or same_stem_x):
                    along_stem = ((o['cy'] - main['cy']) * main['sdir'] >= -0.6 * Sp and
                                  (o['cy'] - main['stip']) * main['sdir'] <= 0.6 * Sp)
                    if along_stem:
                        grp.append(o)
            for g in grp:
                rem.remove(g)
            cu.append({
                'notes': grp,
                'cxm': float(np.mean([g['cx'] for g in grp])),
                'sdir': main['sdir'],
                'sx': main['sx'],
                'tip': main['stip'],
                'hasstem': main['hasstem'],
                'is_rest': False,
            })
        res.append(cu)
    return res


def _analyse(clusters, bin_m, unk, Sp):
    """Measure shared beams (full bridges) and partial beamlet stubs across adjacent stems."""
    flat = [u for cl in clusters for u in cl if not u.get('is_rest')]
    for u in flat:
        u['lv'] = 0
    note_clusters = [cl for cl in clusters if any(not u.get('is_rest') for u in cl)]
    for ci in range(len(note_clusters) - 1):
        for a in note_clusters[ci]:
            if a.get('is_rest'):
                continue
            b = next((u for u in note_clusters[ci + 1]
                      if not u.get('is_rest') and u['sdir'] == a['sdir']), None)
            if not b or not (a['hasstem'] and b['hasstem']):
                continue
            L = 0
            for k in range(4):
                f = _frac(_cov_arr(a['sx'], a['tip'], b['sx'], b['tip'], a['sdir'], k, bin_m, unk, Sp))
                if f is not None and f >= 0.90:
                    L = k + 1
                else:
                    break
            a['lv'] = max(a['lv'], L)
            b['lv'] = max(b['lv'], L)
            if L == 0:
                continue
            ea = eb = 0
            min_lead = max(5, int(round(0.35 * Sp)))
            max_other = max(2, int(round(0.15 * Sp)))
            for k in range(L, 4):
                arr = _cov_arr(a['sx'], a['tip'], b['sx'], b['tip'], a['sdir'], k, bin_m, unk, Sp,
                               lo_sp=0.12, hi_sp=0.12)
                if not arr:
                    break
                La = _lead(arr)
                Lb = _lead(arr[::-1])
                if La >= min_lead and Lb <= max_other:
                    ea += 1
                elif Lb >= min_lead and La <= max_other:
                    eb += 1
                else:
                    break
            a['lv'] = max(a['lv'], L + ea)
            b['lv'] = max(b['lv'], L + eb)
    return flat


def _duration(unit, bin_m, unk, Sp):
    n0 = unit['notes'][0]
    cls = n0.get('class', '')
    is_hollow = ('Half' in cls or 'Whole' in cls or n0.get('type') == 'hollow')
    if unit['lv'] > 0:
        d, m = 0.5 ** unit['lv'], f'beam{unit["lv"]}'
    elif 'Whole' in cls or (is_hollow and not unit['hasstem']):
        d, m = 4.0, 'whole'
    elif is_hollow:
        d, m = 2.0, 'half'
    else:
        f = _flags_at(unit, bin_m, unk, Sp) if unit['hasstem'] else 0
        d, m = 0.5 ** f, (f'flag{f}' if f else 'quarter')
    if any(g.get('dotted') for g in unit['notes']):
        d *= 1.5
        m += '.'
    return d, m


def assign_durations(notes, gray, staves, Sp, beats_per_measure=4, rests=None):
    """Assign duration (in quarter-note beats) and method tags to all notes and rests."""
    _, bin_raw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    H, W = bin_raw.shape
    bin_m = smart_remove_staff_lines(bin_raw, staves, Sp)

    unk = np.zeros_like(bin_m, dtype=np.uint8)
    pad = max(1, int(round(0.06 * Sp)))
    for n in notes:
        y0 = max(0, int(n['y1']) - pad)
        y1 = min(H, int(n['y2']) + pad + 1)
        x0 = max(0, int(n['x1']) - pad)
        x1 = min(W, int(n['x2']) + pad + 1)
        unk[y0:y1, x0:x1] = 1

    notes = find_stems(notes, bin_m, Sp)

    groups = defaultdict(list)
    for n in notes:
        groups[(n['staff'], n.get('measure_in_system', 0))].append(n)

    rest_groups = defaultdict(list)
    if rests:
        for r in rests:
            rest_groups[(r['staff'], r.get('measure_in_system', 0))].append(r)

    all_keys = sorted(set(groups.keys()) | set(rest_groups.keys()))
    report = {}
    STRUCT = {}
    for key in all_keys:
        ns = groups.get(key, [])
        rs = rest_groups.get(key, [])
        cls_ = _build_units(ns, Sp) if ns else []
        flat = _analyse(cls_, bin_m, unk, Sp) if cls_ else []
        for u in flat:
            u['dur'], u['m'] = _duration(u, bin_m, unk, Sp)

        for r in rs:
            dur_r = float(r.get('duration', 1.0))
            if dur_r == 4.0 and beats_per_measure < 4.0:
                dur_r = float(beats_per_measure)
            cls_.append([{
                'notes': [],
                'cxm': float(r['cx']),
                'sdir': 1,
                'sx': float(r['cx']),
                'tip': float(r['cy']),
                'hasstem': False,
                'dur': dur_r,
                'm': r.get('class', 'rest'),
                'is_rest': True,
            }])
        cls_.sort(key=lambda cl: cl[0]['cxm'])

        maj_count = Counter(cl[0]['sdir'] for cl in cls_ if len(cl) == 1 and not cl[0].get('is_rest'))
        maj = maj_count.most_common(1)[0][0] if maj_count else 1

        t1 = t2 = 0.0
        for cl in cls_:
            cl.sort(key=lambda u: (u.get('is_rest', False), u['sdir'] != maj))
            t1 += cl[0]['dur']
            for u in cl[1:]:
                t2 += u['dur']

        STRUCT[key] = cls_
        for u in flat:
            for n in u['notes']:
                n['duration'] = u['dur']
                n['dur_method'] = u['m']
        report[key] = (t1, t2, len(cls_), [cl[0]['m'] for cl in cls_])

    return notes, report, STRUCT
