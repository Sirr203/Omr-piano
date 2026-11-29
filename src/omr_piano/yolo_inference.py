"""Scale-calibrated YOLO inference, tile-seam deduplication, and musical context extraction."""

from collections import defaultdict

import cv2
import numpy as np

from .symbol_detect import filter_header_fp


TILE_SP = 20.0
TILE_SIZE = 800
TILE_OVERLAP = 200

REST_DURATIONS = {
    'restWhole': 4.0, 'restHalf': 2.0, 'restQuarter': 1.0,
    'rest8th': 0.5, 'rest16th': 0.25, 'rest32nd': 0.125, 'rest64th': 0.0625,
}

ACC_MAP = {
    'accidentalSharp': 'sharp',
    'accidentalFlat': 'flat',
    'accidentalNatural': 'natural',
    'accidentalDoubleSharp': 'double-sharp',
    'accidentalDoubleFlat': 'flat-flat',
}


def nms_boxes(boxes, iou_thresh=0.45, iomin_thresh=0.55):
    """Apply greedy NMS over both IoU and IoMin (intersection / min_area).

    IoMin deduplication eliminates truncated fragments clipped near interior tile
    boundaries when an adjacent overlapping tile predicts the full bounding box.
    """
    if not boxes:
        return []
    order = sorted(range(len(boxes)), key=lambda i: float(boxes[i]['conf']), reverse=True)
    kept = []
    for idx in order:
        b = boxes[idx]
        ax1, ay1, ax2, ay2 = b['x1'], b['y1'], b['x2'], b['y2']
        area_a = max(1e-6, (ax2 - ax1) * (ay2 - ay1))
        dup = False
        for k in kept:
            ix1 = max(ax1, k['x1'])
            iy1 = max(ay1, k['y1'])
            ix2 = min(ax2, k['x2'])
            iy2 = min(ay2, k['y2'])
            iw = ix2 - ix1
            ih = iy2 - iy1
            if iw <= 0 or ih <= 0:
                continue
            inter = iw * ih
            area_k = max(1e-6, (k['x2'] - k['x1']) * (k['y2'] - k['y1']))
            iou = inter / (area_a + area_k - inter + 1e-6)
            iomin = inter / min(area_a, area_k)
            if iou >= iou_thresh or iomin >= iomin_thresh:
                dup = True
                break
        if not dup:
            kept.append(b)
    return kept


def predict_tiled_sp(model, bgr, Sp, conf=0.25):
    """Rescale score page to Sp=20px, run overlapping 800x800 tiles, and merge predictions."""
    H, W = bgr.shape[:2]
    scale = TILE_SP / max(Sp, 1e-3)
    rw, rh = max(64, int(round(W * scale))), max(64, int(round(H * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_CUBIC
    resized = cv2.resize(bgr, (rw, rh), interpolation=interp)

    stride = TILE_SIZE - TILE_OVERLAP
    xs_starts = list(range(0, max(1, rw - TILE_SIZE + 1), stride))
    if not xs_starts or xs_starts[-1] + TILE_SIZE < rw:
        xs_starts.append(max(0, rw - TILE_SIZE))
    ys_starts = list(range(0, max(1, rh - TILE_SIZE + 1), stride))
    if not ys_starts or ys_starts[-1] + TILE_SIZE < rh:
        ys_starts.append(max(0, rh - TILE_SIZE))

    by_cls = defaultdict(list)
    for y0 in ys_starts:
        for x0 in xs_starts:
            y1 = min(rh, y0 + TILE_SIZE)
            x1 = min(rw, x0 + TILE_SIZE)
            tile = resized[y0:y1, x0:x1]
            th, tw = tile.shape[:2]
            if th < TILE_SIZE or tw < TILE_SIZE:
                canvas = np.full((TILE_SIZE, TILE_SIZE, 3), 255, dtype=np.uint8)
                canvas[:th, :tw] = tile
                tile_in = canvas
            else:
                tile_in = tile

            res = model.predict(tile_in, imgsz=TILE_SIZE, conf=conf, iou=0.65, max_det=300, verbose=False)
            for box in res[0].boxes:
                cls_name = model.names[int(box.cls)]
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                if bx1 >= tw or by1 >= th:
                    continue
                bx2_c, by2_c = min(bx2, tw), min(by2, th)
                if cls_name != 'augmentationDot':
                    touch_inner_x = (bx1 <= 2.5 and x0 > 0) or (bx2_c >= tw - 2.5 and x1 < rw)
                    touch_inner_y = (by1 <= 2.5 and y0 > 0) or (by2_c >= th - 2.5 and y1 < rh)
                    if touch_inner_x and (bx2_c - bx1) < 0.55 * TILE_SP:
                        continue
                    if touch_inner_y and (by2_c - by1) < 0.55 * TILE_SP:
                        continue

                gx1, gy1 = (bx1 + x0) / scale, (by1 + y0) / scale
                gx2, gy2 = (bx2_c + x0) / scale, (by2_c + y0) / scale
                by_cls[cls_name].append({
                    'x1': gx1, 'y1': gy1, 'x2': gx2, 'y2': gy2,
                    'cx': (gx1 + gx2) / 2.0, 'cy': (gy1 + gy2) / 2.0,
                    'class': cls_name, 'conf': float(box.conf),
                })

    merged = []
    nh_boxes = []
    for cls_name, items in by_cls.items():
        if 'notehead' in cls_name.lower():
            nh_boxes.extend(items)
        else:
            merged.extend(nms_boxes(items, iou_thresh=0.45, iomin_thresh=0.55))
    merged.extend(nms_boxes(nh_boxes, iou_thresh=0.45, iomin_thresh=0.55))
    return merged


def predict_fullpage_multiscale(model, bgr, Sp, conf=0.15):
    """Sp-calibrated multi-scale ensemble for legacy 168-class full-page models."""
    H, W = bgr.shape[:2]
    long_side = max(H, W)
    target_eff_sps = [8.0, 9.5, 11.0, 13.0, 15.0]
    scales = []
    for eff_sp in target_eff_sps:
        sz = int(round(long_side * (eff_sp / max(Sp, 1e-3)) / 32.0)) * 32
        sz = max(640, min(2048, sz))
        if sz not in scales:
            scales.append(sz)
    if not scales:
        scales = [1024, 1280, 1536]

    raw = []
    for sc in scales:
        res = model.predict(bgr, imgsz=sc, conf=conf, iou=0.85, max_det=1000, verbose=False)
        for box in res[0].boxes:
            cls_name = model.names[int(box.cls)]
            x1, y1, x2, y2 = box.xyxy[0].tolist()
            raw.append({
                'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2,
                'cx': (x1 + x2) / 2.0, 'cy': (y1 + y2) / 2.0,
                'class': cls_name, 'conf': float(box.conf), 'scale': sc,
            })

    dist_th = 0.60 * Sp
    min_votes = 2 if len(scales) >= 3 else 1
    nh_raw = [d for d in raw if 'notehead' in d['class'].lower()]
    other_raw = [d for d in raw if 'notehead' not in d['class'].lower() and d['conf'] >= 0.25]

    n = len(nh_raw)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if (nh_raw[i]['cx'] - nh_raw[j]['cx']) ** 2 + (nh_raw[i]['cy'] - nh_raw[j]['cy']) ** 2 < dist_th ** 2:
                ri, rj = find(i), find(j)
                if ri != rj:
                    parent[ri] = rj

    clusters = defaultdict(list)
    for i in range(n):
        clusters[find(i)].append(nh_raw[i])

    out = []
    for members in clusters.values():
        if len({m['scale'] for m in members}) < min_votes:
            continue
        best = max(members, key=lambda m: m['conf'])
        out.append({
            'x1': float(np.median([m['x1'] for m in members])),
            'y1': float(np.median([m['y1'] for m in members])),
            'x2': float(np.median([m['x2'] for m in members])),
            'y2': float(np.median([m['y2'] for m in members])),
            'cx': float(np.median([m['cx'] for m in members])),
            'cy': float(np.median([m['cy'] for m in members])),
            'class': best['class'], 'conf': best['conf'],
        })

    by_cls = defaultdict(list)
    for d in other_raw:
        by_cls[d['class']].append(d)
    for items in by_cls.values():
        out.extend(nms_boxes(items, iou_thresh=0.45, iomin_thresh=0.55))
    return out


def infer_clefs(detections, staves, Sp):
    """Assign initial G/F clef per staff from left-margin clef detections."""
    clefs = {}
    centers = [(s['y_top'] + s['y_bot']) / 2.0 for s in staves]
    best_conf = {}
    for d in detections:
        cname = d['class']
        if cname not in ('clefG', 'clefF'):
            continue
        si = int(np.argmin([abs(d['cy'] - c) for c in centers]))
        s = staves[si]
        if d['cx'] < s.get('x_left', 0) + 5.0 * Sp and d['conf'] > best_conf.get(si, -1):
            clefs[si] = 'G' if cname == 'clefG' else 'F'
            best_conf[si] = d['conf']
    return clefs


def infer_key_fifths(detections, staves, Sp):
    """Count key-signature sharps/flats in the first staff header."""
    if not staves:
        return None
    s0 = staves[0]
    x_left = s0.get('x_left', 0)
    sharps = [d for d in detections
              if d['class'] in ('keySharp', 'accidentalSharp')
              and s0['y_top'] - 1.5 * Sp <= d['cy'] <= s0['y_bot'] + 1.5 * Sp
              and x_left + 1.5 * Sp <= d['cx'] <= x_left + 9.0 * Sp]
    flats = [d for d in detections
             if d['class'] in ('keyFlat', 'accidentalFlat')
             and s0['y_top'] - 1.5 * Sp <= d['cy'] <= s0['y_bot'] + 1.5 * Sp
             and x_left + 1.5 * Sp <= d['cx'] <= x_left + 9.0 * Sp]
    if sharps and len(sharps) >= len(flats):
        return min(7, len(sharps))
    if flats and len(flats) > len(sharps):
        return -min(7, len(flats))
    return None


def infer_time_sig(detections, staves, Sp):
    """Parse initial time signature from top staff header symbols."""
    if not staves:
        return None
    s0 = staves[0]
    x_left = s0.get('x_left', 0)
    ts = [d for d in detections
          if d['class'].startswith('timeSig')
          and s0['y_top'] - Sp <= d['cy'] <= s0['y_bot'] + Sp
          and d['cx'] <= x_left + 12.0 * Sp]
    if not ts:
        return None
    for d in ts:
        if d['class'] == 'timeSigCommon':
            return 4, 4
        if d['class'] == 'timeSigCutCommon':
            return 2, 2
    digits = [d for d in ts if d['class'][7:].isdigit()]
    if len(digits) >= 2:
        digits.sort(key=lambda d: d['cy'])
        top = int(digits[0]['class'][7:])
        bot = int(digits[-1]['class'][7:])
        if bot in (2, 4, 8, 16) and 1 <= top <= 12:
            return top, bot
    return None


def attach_yolo_accidentals_and_dots(notes, detections, staves, Sp):
    """Attach YOLO-detected accidentals (left of note) and augmentation dots (right of note)."""
    accs = [d for d in detections if d['class'] in ACC_MAP]
    dots = [d for d in detections if d['class'] == 'augmentationDot']

    for n in notes:
        n.setdefault('acc', None)
        n.setdefault('dotted', False)

    for a in accs:
        si = min(range(len(staves)), key=lambda i: abs(a['cy'] - (staves[i]['y_top'] + staves[i]['y_bot']) / 2.0))
        if a['cx'] < staves[si].get('x_left', 0) + 5.5 * Sp:
            continue
        cands = [n for n in notes
                 if 0.05 * Sp < n['x1'] - a['cx'] < 2.6 * Sp and abs(n['cy'] - a['cy']) < 0.75 * Sp]
        if cands:
            nearest = min(cands, key=lambda n: n['x1'] - a['cx'])
            nearest['acc'] = ACC_MAP[a['class']]

    for dot in dots:
        cands = [n for n in notes
                 if 0.05 * Sp < dot['cx'] - n['x2'] < 1.0 * Sp and abs(dot['cy'] - n['cy']) < 0.55 * Sp]
        if cands:
            nearest = min(cands, key=lambda n: dot['cx'] - n['x2'])
            nearest['dotted'] = True
    return notes


def fill_missed_noteheads(masked_smart, yolo_notes, staves, Sp, exclude_boxes=None):
    """Recover any solid noteheads missed by YOLO using Sp-calibrated morphological opening."""
    ax = max(2, int(round(0.34 * Sp)))
    ay = max(2, int(round(0.30 * Sp)))
    ek = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * ax + 1, 2 * ay + 1))
    opened = cv2.morphologyEx(masked_smart, cv2.MORPH_OPEN, ek)
    nl, _, st, cen = cv2.connectedComponentsWithStats(opened, connectivity=8)

    E = np.array([[n['cx'], n['cy']] for n in yolo_notes]) if yolo_notes else np.empty((0, 2))
    added = []
    for i in range(1, nl):
        x, y, w, h, area = st[i]
        if not (0.55 * Sp <= w <= 2.0 * Sp and 0.45 * Sp <= h <= 2.2 * Sp and area >= 0.35 * w * h):
            continue
        cx_b, cy_b = float(cen[i][0]), float(cen[i][1])
        if len(E) and np.min(np.hypot(E[:, 0] - cx_b, E[:, 1] - cy_b)) < 0.55 * Sp:
            continue
        if h > 1.5 * Sp:
            hw = 0.45 * Sp
            for cy_new in (y + hw, y + h - hw):
                added.append({
                    'cx': cx_b, 'cy': float(cy_new),
                    'x1': float(x), 'y1': float(cy_new - hw),
                    'x2': float(x + w), 'y2': float(cy_new + hw),
                    'class': 'noteheadBlack', 'conf': 0.45, 'type': 'solid',
                })
        else:
            added.append({
                'cx': cx_b, 'cy': cy_b,
                'x1': float(x), 'y1': float(y),
                'x2': float(x + w), 'y2': float(y + h),
                'class': 'noteheadBlack', 'conf': 0.50, 'type': 'solid',
            })
    return filter_header_fp(added, staves, Sp, exclude_boxes=exclude_boxes)
