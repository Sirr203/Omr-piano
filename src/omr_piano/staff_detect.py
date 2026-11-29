"""Scale-invariant staff line and piano grand-staff system detection."""

import cv2
import numpy as np


def _to_gray2d(gray):
    """Normalize input image to a strict 2D uint8 grayscale array."""
    if gray.ndim == 3:
        if gray.shape[2] == 1:
            return gray[:, :, 0]
        if gray.shape[2] == 4:
            return cv2.cvtColor(gray, cv2.COLOR_BGRA2GRAY)
        return cv2.cvtColor(gray, cv2.COLOR_BGR2GRAY)
    return gray


def detect_staff_systems(gray):
    """Detect 5-line musical staves, inter-line spacing Sp, and system groupings.

    Uses horizontal morphological opening followed by 1D dynamic programming over
    candidate 5-line tuples so stray horizontal elements (volta brackets, long beams,
    ottava brackets) do not shift staff grouping out of phase. Systems are grouped via
    left-margin grand-staff framing barlines with an adaptive gap-jump fallback.

    Args:
        gray: 2D (or single/multi-channel) image array.

    Returns:
        List of dicts with keys: lines, sp, y_top, y_bot, x_left, x_right, system.
    """
    gray = _to_gray2d(gray)
    H, W = gray.shape
    _, b = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    k = max(20, int(W * 0.10))
    horiz = cv2.morphologyEx(b, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k, 1)))
    rows = (horiz > 0).sum(axis=1) / float(W)
    peak_rows = np.where(rows > 0.35)[0]
    if len(peak_rows) == 0:
        return []

    lines = []
    line_covs = []
    cur = [peak_rows[0]]
    for y in peak_rows[1:]:
        if y - cur[-1] <= 2:
            cur.append(y)
        else:
            lines.append(float(np.mean(cur)))
            line_covs.append(float(rows[cur].max()))
            cur = [y]
    lines.append(float(np.mean(cur)))
    line_covs.append(float(rows[cur].max()))

    # Evaluate valid 5-line candidates using both adjacent gaps and full 4-space spans.
    n_lines = len(lines)
    cands = {}
    max_step_gap = max(12.0, H * 0.05)
    for i in range(n_lines):
        sp_set = set()
        for j in range(i + 1, min(n_lines, i + 4)):
            sp_c = lines[j] - lines[i]
            if 3.0 <= sp_c <= max_step_gap:
                sp_set.add(round(sp_c, 2))
        for k4 in range(i + 4, min(n_lines, i + 7)):
            sp_c = (lines[k4] - lines[i]) / 4.0
            if 3.0 <= sp_c <= max_step_gap:
                sp_set.add(round(sp_c, 2))

        for sp_cand in sp_set:
            picked = [i]
            tol = max(3.5, 0.36 * sp_cand)
            search_start = i + 1
            ok = True
            for m in range(1, 5):
                target = lines[i] + m * sp_cand
                best_k = None
                best_err = tol + 1.0
                for k_idx in range(search_start, n_lines):
                    err = abs(lines[k_idx] - target)
                    if err < best_err:
                        best_err = err
                        best_k = k_idx
                    if lines[k_idx] > target + tol:
                        break
                if best_k is None or best_k == picked[-1]:
                    ok = False
                    break
                picked.append(best_k)
                search_start = best_k + 1

            if not ok or len(picked) != 5:
                continue
            ys = np.array([lines[idx] for idx in picked], dtype=float)
            cs = np.array([line_covs[idx] for idx in picked], dtype=float)
            g = np.diff(ys)
            if g.min() < 3.0 or g.max() > 1.65 * g.min():
                continue
            if cs.min() < 0.65 * cs.max():
                continue

            key = tuple(picked)
            if key not in cands:
                gap_cv = float(np.std(g) / (np.mean(g) + 1e-6))
                cov_cv = float(np.std(cs) / (np.mean(cs) + 1e-6))
                score = float(np.mean(cs)) * 2.0 - 1.5 * gap_cv - 1.2 * cov_cv
                cands[key] = score

    # Globally optimal non-overlapping selection via 1D dynamic programming.
    sorted_cands = sorted(cands.items(), key=lambda kv: (kv[0][0], kv[0][-1]))
    staves = []
    if sorted_cands:
        m = len(sorted_cands)
        dp = [s for _, s in sorted_cands]
        nxt = [-1] * m
        for i in range(m - 1, -1, -1):
            end_i = sorted_cands[i][0][-1]
            best_val = dp[i]
            best_j = -1
            for j in range(i + 1, m):
                if sorted_cands[j][0][0] > end_i:
                    val = sorted_cands[i][1] + dp[j]
                    if val > best_val:
                        best_val = val
                        best_j = j
            dp[i] = best_val
            nxt[i] = best_j

        cur_idx = int(np.argmax(dp))
        while cur_idx != -1:
            staves.append([lines[k_idx] for k_idx in sorted_cands[cur_idx][0]])
            cur_idx = nxt[cur_idx]

    out = []
    for ls in staves:
        sp = (ls[-1] - ls[0]) / 4.0
        y0 = max(0, int(ls[0] - 2))
        y1 = min(H, int(ls[-1] + 3))
        cols = np.where((horiz[y0:y1, :] > 0).sum(axis=0) >= 3)[0]
        x_left = int(cols[0]) if len(cols) else 0
        x_right = int(cols[-1]) if len(cols) else W
        out.append(dict(
            lines=ls, sp=sp, y_top=ls[0], y_bot=ls[-1],
            x_left=x_left, x_right=x_right,
        ))

    if len(out) >= 2:
        med_sp = float(np.median([s['sp'] for s in out]))
        gaps = [out[i + 1]['y_top'] - out[i]['y_bot'] for i in range(len(out) - 1)]

        # Primary criterion: check left-border vertical barlines bridging piano grand-staves.
        connected = []
        for i in range(len(out) - 1):
            ga = max(0, int(round(out[i]['y_bot'] + 2)))
            gb = min(H, int(round(out[i + 1]['y_top'] - 1)))
            if gb - ga < max(4, int(round(med_sp * 0.5))):
                connected.append(False)
                continue
            xl = min(out[i]['x_left'], out[i + 1]['x_left'])
            xa = max(0, int(round(xl - 0.8 * med_sp)))
            xb = min(W, int(round(xl + 1.5 * med_sp)))
            if xb <= xa:
                connected.append(False)
                continue
            strip = (b[ga:gb, xa:xb] > 0).mean(axis=0)
            connected.append(float(strip.max()) >= 0.78)

        if any(connected):
            sys_id = [0]
            for is_conn in connected:
                sys_id.append(sys_id[-1] + (0 if is_conn else 1))
        else:
            g = np.array(gaps, dtype=float)
            thresh = 2.5 * min(gaps) if min(gaps) > 0 else med_sp * 9
            if len(g) > 1:
                order = np.argsort(g)
                jumps = np.diff(g[order])
                cut = int(np.argmax(jumps)) if len(jumps) else 0
                thresh = float((g[order][cut] + g[order][cut + 1]) / 2) if len(jumps) else float(g.mean())
            sys_id = [0]
            for gp in gaps:
                sys_id.append(sys_id[-1] + (1 if gp > thresh else 0))

        for s, sid in zip(out, sys_id):
            s['system'] = sid
    else:
        for s in out:
            s['system'] = 0

    return out
