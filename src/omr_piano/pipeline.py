"""End-to-end OMR pipelines (YOLO+CV hybrid and pure-CV fallback) for images and PDFs."""

import argparse
import contextlib
import json
import os
import subprocess
import sys
import tempfile
import zipfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np

from .mxl_exporter import export_mxl
from .rhythm_engine import assign_durations
from .staff_detect import _to_gray2d, detect_staff_systems
from .symbol_detect import (
    _detect_hollow,
    assign_pitch_measure,
    detect_accidentals_cv,
    detect_all,
    detect_barlines_per_system,
    detect_dots,
    filter_header_fp,
    smart_remove_staff_lines,
)
from .yolo_inference import (
    REST_DURATIONS,
    attach_yolo_accidentals_and_dots,
    fill_missed_noteheads,
    infer_clefs,
    infer_key_fifths,
    infer_time_sig,
    predict_fullpage_multiscale,
    predict_tiled_sp,
)

_MODEL_CACHE = {}


def _imread_gray_safe(path):
    """Read grayscale 2D image with Unicode-path support via np.fromfile fallback."""
    im = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if im is None and os.path.exists(path):
        buf = np.fromfile(path, dtype=np.uint8)
        im = cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE)
    return _to_gray2d(im)


def _pdf_to_images_winrt(pdf_path, dpi, out_dir):
    """Render PDF pages on Windows 10/11 via built-in Windows.Data.Pdf WinRT API."""
    ps_script = os.path.join(out_dir, '_render_pdf.ps1')
    with open(ps_script, 'w', encoding='utf-8') as f:
        f.write(
            'param([string]$PdfPath, [string]$OutDir, [double]$Dpi)\n'
            'Add-Type -AssemblyName System.Runtime.WindowsRuntime\n'
            '[Windows.Data.Pdf.PdfDocument, Windows.Data.Pdf, ContentType=WindowsRuntime] | Out-Null\n'
            '$asTaskG = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {\n'
            '    $_.Name -eq "AsTask" -and $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 })[0]\n'
            '$asTaskV = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {\n'
            '    $_.Name -eq "AsTask" -and -not $_.IsGenericMethodDefinition -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq "IAsyncAction" })[0]\n'
            '$fsIn = [System.IO.File]::OpenRead($PdfPath)\n'
            '$rasIn = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fsIn)\n'
            '$tDoc = $asTaskG.MakeGenericMethod([Windows.Data.Pdf.PdfDocument]).Invoke($null, @([Windows.Data.Pdf.PdfDocument]::LoadFromStreamAsync($rasIn)))\n'
            '$tDoc.Wait(-1) | Out-Null\n'
            '$doc = $tDoc.Result\n'
            'for ($i = 0; $i -lt $doc.PageCount; $i++) {\n'
            '    $page = $doc.GetPage([uint32]$i)\n'
            '    $opts = New-Object Windows.Data.Pdf.PdfPageRenderOptions\n'
            '    $opts.DestinationWidth = [uint32][Math]::Round($page.Size.Width * $Dpi / 96.0)\n'
            '    $opts.DestinationHeight = [uint32][Math]::Round($page.Size.Height * $Dpi / 96.0)\n'
            '    $outPng = Join-Path $OutDir ("page_{0:D4}.png" -f ($i + 1))\n'
            '    $fsOut = [System.IO.File]::Create($outPng)\n'
            '    $rasOut = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($fsOut)\n'
            '    $tRen = $asTaskV.Invoke($null, @($page.RenderToStreamAsync($rasOut, $opts)))\n'
            '    $tRen.Wait(-1) | Out-Null\n'
            '    $rasOut.Dispose(); $fsOut.Close(); $page.Dispose()\n'
            '}\n'
            '$doc = $null; $tDoc = $null\n'
            '[Environment]::Exit(0)\n'
        )
    res = subprocess.run(
        ['powershell', '-NoProfile', '-ExecutionPolicy', 'Bypass',
         '-File', ps_script, os.path.abspath(pdf_path), out_dir, str(dpi)],
        capture_output=True, timeout=300,
    )
    pngs = [f for f in os.listdir(out_dir) if f.lower().endswith('.png')]
    return res.returncode == 0 and len(pngs) > 0


def pdf_to_images(pdf_path, dpi=300):
    """Render all PDF pages to grayscale images (pdftoppm -> PyMuPDF -> WinRT)."""
    with tempfile.TemporaryDirectory() as tmp:
        prefix = os.path.join(tmp, 'page')
        used_backend = False
        try:
            result = subprocess.run(['pdftoppm', '-gray', '-r', str(dpi), pdf_path, prefix],
                                    capture_output=True, timeout=180)
            if result.returncode == 0:
                used_backend = True
        except FileNotFoundError:
            pass

        if not used_backend:
            try:
                import fitz
                doc = fitz.open(pdf_path)
                pages = []
                mat = fitz.Matrix(dpi / 72.0, dpi / 72.0)
                for page in doc:
                    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csGRAY, alpha=False)
                    im = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width).copy()
                    pages.append(im)
                if pages:
                    return pages
            except ImportError:
                pass

        if not used_backend and sys.platform == 'win32':
            used_backend = _pdf_to_images_winrt(pdf_path, dpi, tmp)

        if not used_backend:
            raise RuntimeError(
                'Unable to render PDF. Install Poppler (pdftoppm) or PyMuPDF (pip install pymupdf).'
            )

        files = sorted(f for f in os.listdir(tmp) if f.endswith(('.pgm', '.ppm', '.png')))
        if not files:
            raise RuntimeError('PDF renderer produced no output images.')
        pages = [_imread_gray_safe(os.path.join(tmp, fn)) for fn in files]
        pages = [im for im in pages if im is not None]
        if not pages:
            raise RuntimeError('Failed to decode rendered PDF pages.')
        return pages


def load_inputs(path, dpi=300):
    """Load an image or multi-page PDF as a list of 2D grayscale images."""
    ext = os.path.splitext(path)[1].lower()
    if ext == '.pdf':
        pages = pdf_to_images(path, dpi=dpi)
        print(f'[1/5] Rendered PDF -> {len(pages)} page(s) at {dpi} DPI')
        return pages
    img = _imread_gray_safe(path)
    if img is None:
        raise RuntimeError(f'Unable to read image: {path}')
    print(f'[1/5] Loaded image {img.shape[1]}x{img.shape[0]} px')
    return [img]


def save_debug_overlay(gray, detect_result, out_path):
    """Save diagnostic visualization (staves=red, solid=green, hollow=orange, rests=blue, barlines=purple)."""
    c = cv2.cvtColor(_to_gray2d(gray), cv2.COLOR_GRAY2BGR)
    staves = detect_result['staves']
    for s in staves:
        for y in s['lines']:
            cv2.line(c, (int(s.get('x_left', 0)), int(y)),
                     (int(s.get('x_right', c.shape[1])), int(y)), (0, 0, 200), 1)
        cv2.putText(c, f"Sp={s['sp']:.1f}", (5, int(s['y_top']) - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 200), 1)

    for n in detect_result.get('solid', []):
        cv2.rectangle(c, (int(n['x1']), int(n['y1'])), (int(n['x2']), int(n['y2'])), (0, 200, 0), 2)
        cv2.putText(c, n.get('note', ''), (int(n['x1']), int(n['y1']) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 180, 0), 1)
    for n in detect_result.get('hollow', []):
        cv2.rectangle(c, (int(n['x1']), int(n['y1'])), (int(n['x2']), int(n['y2'])), (0, 140, 255), 2)
        cv2.putText(c, n.get('note', '?'), (int(n['x1']), int(n['y1']) - 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 100, 255), 1)
    for r in detect_result.get('rests', []):
        cv2.rectangle(c, (int(r['x1']), int(r['y1'])), (int(r['x2']), int(r['y2'])), (255, 160, 0), 2)

    bars = detect_result.get('barlines', {})
    if isinstance(bars, dict):
        by_sys = {}
        for s in staves:
            by_sys.setdefault(s.get('system', 0), []).append(s)
        for sid, xs in bars.items():
            ss = by_sys.get(sid, [])
            yt = int(min(s['y_top'] for s in ss) - 10) if ss else 0
            yb = int(max(s['y_bot'] for s in ss) + 10) if ss else c.shape[0]
            for x in xs:
                cv2.line(c, (x, yt), (x, yb), (200, 0, 200), 2)
    else:
        for x in bars:
            cv2.line(c, (x, 0), (x, c.shape[0]), (200, 0, 200), 2)

    cv2.imwrite(out_path, c)
    print(f'  -> Saved overlay: {out_path}')


def _merge_page_state(staves, notes, report, STRUCT, bars, clefs_page,
                      merged_staves, merged_notes, all_reports, merged_STRUCT, merged_bars, merged_clefs,
                      staff_off, sys_off):
    page_sys_count = max(s.get('system', 0) for s in staves) + 1
    for s in staves:
        s_copy = dict(s)
        s_copy['system'] = s.get('system', 0) + sys_off
        merged_staves.append(s_copy)
    for n in notes:
        n['staff'] += staff_off
        n['system'] += sys_off
        merged_notes.append(n)
    for (st_i, m_i), val in STRUCT.items():
        merged_STRUCT[(st_i + staff_off, m_i)] = val
    for (st_i, m_i), val in report.items():
        all_reports[(st_i + staff_off, m_i)] = val
    if isinstance(bars, dict):
        for sid, xs in bars.items():
            merged_bars[sid + sys_off] = xs
    if clefs_page:
        for si, cf in clefs_page.items():
            merged_clefs[si + staff_off] = cf
    return staff_off + len(staves), sys_off + page_sys_count


def run_cv(input_path, output_mxl, key_fifths=0, beats=4, beat_type=4, tempo=80,
           dpi=300, title=None, debug=False):
    """Run the pure-CV OMR pipeline (no YOLO/GPU required)."""
    if title is None:
        title = os.path.splitext(os.path.basename(input_path))[0]

    pages = load_inputs(input_path, dpi=dpi)
    beat_total = float(beats) * (4.0 / float(beat_type))

    merged_staves, merged_notes = [], []
    merged_STRUCT, merged_bars, all_reports, merged_clefs = {}, {}, {}, {}
    staff_off = sys_off = 0

    for p_idx, gray in enumerate(pages):
        tag = f'[Page {p_idx + 1}/{len(pages)}] ' if len(pages) > 1 else ''
        print(f'[2/5] {tag}Detecting staves, noteheads, barlines (CV)...')
        det = detect_all(gray)
        staves, Sp, notes, bars = det['staves'], det['Sp'], det['notes'], det['barlines']
        n_bars = sum(len(v) for v in bars.values()) if isinstance(bars, dict) else len(bars)
        print(f'  Staves={len(staves)} Sp={Sp:.1f}px | Solid={len(det["solid"])} Hollow={len(det["hollow"])} Bars={n_bars}')

        if debug:
            suffix = f'_overlay_p{p_idx + 1}.png' if len(pages) > 1 else '_overlay.png'
            save_debug_overlay(gray, det, os.path.splitext(output_mxl)[0] + suffix)
        if not staves or not notes:
            continue

        print(f'[3/5] {tag}Inferring rhythm (stems/beams/flags)...')
        notes, report, STRUCT = assign_durations(notes, gray, staves, Sp, beats_per_measure=beat_total)
        staff_off, sys_off = _merge_page_state(
            staves, notes, report, STRUCT, bars, None,
            merged_staves, merged_notes, all_reports, merged_STRUCT, merged_bars, merged_clefs,
            staff_off, sys_off,
        )

    if not merged_notes:
        print('Warning: no notes detected.')
        return None

    ok = sum(1 for t1, *_ in all_reports.values() if abs(t1 - beat_total) < 1e-6)
    total = len(all_reports)
    print(f'[4/5] Valid measures ({int(beats)}/{int(beat_type)}): {ok}/{total}')
    print(f'[5/5] Exporting {output_mxl}...')
    export_mxl(
        merged_notes, merged_STRUCT, merged_staves, output_mxl,
        beats_per_measure=beat_total, key_fifths=key_fifths, tempo=tempo, title=title,
        time_beats=int(beats), time_type=int(beat_type), barlines_by_sys=merged_bars,
    )
    return output_mxl


def run_yolo(input_path, output_mxl, model_path,
             key_fifths=None, beats=None, beat_type=4, tempo=80,
             dpi=300, title=None, debug=False, conf=0.25, mode='auto'):
    """Run the hybrid YOLO+CV pipeline (auto-detects V2 tiled vs V1 fullpage models)."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError('ultralytics is required for YOLO mode: pip install ultralytics') from exc

    if title is None:
        title = os.path.splitext(os.path.basename(input_path))[0]

    if isinstance(model_path, (str, os.PathLike)):
        model = YOLO(str(model_path))
        model_label = str(model_path)
    else:
        model = model_path
        model_label = getattr(model, 'ckpt_path', 'YOLO(cached)')

    nc = len(model.names)
    use_mode = ('tile' if nc <= 40 else 'fullpage') if mode == 'auto' else mode
    print(f'Model: {model_label} ({nc} classes, mode={use_mode})')

    pages = load_inputs(input_path, dpi=dpi)
    merged_staves, merged_notes = [], []
    merged_STRUCT, merged_bars, merged_clefs, all_reports = {}, {}, {}, {}
    staff_off = sys_off = 0

    inferred_key = key_fifths
    inferred_time = (int(beats), int(beat_type)) if beats is not None else None

    for p_idx, gray in enumerate(pages):
        tag = f'[Page {p_idx + 1}/{len(pages)}] ' if len(pages) > 1 else ''
        staves = detect_staff_systems(gray)
        if not staves:
            continue
        Sp = float(np.median([s['sp'] for s in staves]))
        H, _ = gray.shape
        bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

        print(f'[2/5] {tag}Detecting staves (staves={len(staves)}, Sp={Sp:.1f}px) + YOLO...')
        if use_mode == 'tile':
            dets = predict_tiled_sp(model, bgr, Sp, conf=conf)
        else:
            dets = predict_fullpage_multiscale(model, bgr, Sp, conf=min(conf, 0.15))

        clefs_page = infer_clefs(dets, staves, Sp)
        if p_idx == 0:
            if inferred_key is None:
                k_auto = infer_key_fifths(dets, staves, Sp)
                inferred_key = k_auto if k_auto is not None else 0
                print(f'  Auto key_fifths = {inferred_key}')
            if inferred_time is None:
                t_auto = infer_time_sig(dets, staves, Sp)
                inferred_time = t_auto if t_auto is not None else (4, 4)
                print(f'  Auto time_sig = {inferred_time[0]}/{inferred_time[1]}')

        yolo_notes, exclude_boxes, rests_raw = [], [], []
        for d in dets:
            cn = d['class']
            if 'notehead' in cn.lower():
                d_copy = dict(d)
                d_copy['type'] = 'hollow' if ('Half' in cn or 'Whole' in cn or 'Open' in cn) else 'solid'
                yolo_notes.append(d_copy)
            elif cn in REST_DURATIONS:
                r_copy = dict(d)
                r_copy['duration'] = REST_DURATIONS[cn]
                rests_raw.append(r_copy)
                exclude_boxes.append(d)
            elif cn.startswith(('clef', 'timeSig', 'key', 'accidental')):
                exclude_boxes.append(d)

        yolo_notes = filter_header_fp(yolo_notes, staves, Sp, exclude_boxes=exclude_boxes)

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
        masked_smart = smart_remove_staff_lines(binary, staves, Sp)
        ymin = max(0, int(min(s['y_top'] for s in staves) - 4 * Sp))
        ymax = min(H, int(max(s['y_bot'] for s in staves) + 4 * Sp))
        masked_roi = masked_smart.copy()
        masked_roi[:ymin, :] = 0
        masked_roi[ymax:, :] = 0

        blob_extra = fill_missed_noteheads(masked_roi, yolo_notes, staves, Sp, exclude_boxes=exclude_boxes)
        hollow_extra = []
        if sum(1 for n in yolo_notes if n['type'] == 'hollow') == 0:
            binary_roi = binary.copy()
            binary_roi[:ymin, :] = 0
            binary_roi[ymax:, :] = 0
            cand_h = filter_header_fp(_detect_hollow(binary_roi, masked_roi, staves, Sp),
                                      staves, Sp, exclude_boxes=exclude_boxes)
            hollow_extra = [
                h for h in cand_h
                if not any(abs(h['cx'] - n['cx']) < 0.65 * Sp and abs(h['cy'] - n['cy']) < 0.65 * Sp
                           for n in yolo_notes + blob_extra)
            ]

        all_notes = yolo_notes + blob_extra + hollow_extra
        print(f'  YOLO={len(yolo_notes)} | CV_solid_extra={len(blob_extra)} | CV_hollow_extra={len(hollow_extra)} | Rests={len(rests_raw)}')

        bars = detect_barlines_per_system(binary, staves, Sp)
        all_notes = assign_pitch_measure(all_notes, staves, bars, Sp, clefs_by_staff=clefs_page)
        rests_raw = assign_pitch_measure(rests_raw, staves, bars, Sp, clefs_by_staff=clefs_page)

        all_notes = detect_dots(masked_roi, all_notes, Sp)
        all_notes = detect_accidentals_cv(masked_roi, all_notes, staves, Sp)
        all_notes = attach_yolo_accidentals_and_dots(all_notes, dets, staves, Sp)

        if debug:
            det_dict = dict(
                staves=staves, Sp=Sp,
                solid=[n for n in all_notes if n['type'] == 'solid'],
                hollow=[n for n in all_notes if n['type'] == 'hollow'],
                rests=rests_raw, notes=all_notes, barlines=bars,
            )
            suffix = f'_overlay_p{p_idx + 1}.png' if len(pages) > 1 else '_overlay.png'
            save_debug_overlay(gray, det_dict, os.path.splitext(output_mxl)[0] + suffix)

        t_beats, t_type = inferred_time if inferred_time else (4, 4)
        beat_total = float(t_beats) * (4.0 / float(t_type))

        print(f'[3/5] {tag}Inferring rhythm (stems/beams/flags)...')
        all_notes, report, STRUCT = assign_durations(
            all_notes, gray, staves, Sp, beats_per_measure=beat_total, rests=rests_raw,
        )
        staff_off, sys_off = _merge_page_state(
            staves, all_notes, report, STRUCT, bars, clefs_page,
            merged_staves, merged_notes, all_reports, merged_STRUCT, merged_bars, merged_clefs,
            staff_off, sys_off,
        )

    if not merged_notes:
        print('Warning: no notes detected.')
        return None

    t_beats, t_type = inferred_time if inferred_time else (4, 4)
    beat_total = float(t_beats) * (4.0 / float(t_type))
    ok = sum(1 for t1, *_ in all_reports.values() if abs(t1 - beat_total) < 1e-6)
    total = len(all_reports)
    print(f'[4/5] Valid measures ({t_beats}/{t_type}): {ok}/{total}')
    print(f'[5/5] Exporting {output_mxl}...')
    export_mxl(
        merged_notes, merged_STRUCT, merged_staves, output_mxl,
        beats_per_measure=beat_total,
        key_fifths=inferred_key if inferred_key is not None else 0,
        tempo=tempo, title=title,
        time_beats=t_beats, time_type=t_type,
        barlines_by_sys=merged_bars, clefs_by_staff=merged_clefs,
    )
    print(f'Done: {output_mxl} ({ok}/{total} measures match meter)')
    return output_mxl


def _get_cached_model(model_path):
    from ultralytics import YOLO
    ap = os.path.abspath(model_path)
    if ap not in _MODEL_CACHE:
        _MODEL_CACHE[ap] = YOLO(ap)
    return _MODEL_CACHE[ap]


def _inspect_mxl(mxl_path):
    info = {}
    try:
        with zipfile.ZipFile(mxl_path) as z:
            root = ET.fromstring(z.read('score.xml'))
        info['measures'] = len(root.findall('.//measure'))
        fifths = root.findtext('.//attributes/key/fifths')
        beats = root.findtext('.//attributes/time/beats')
        beat_type = root.findtext('.//attributes/time/beat-type')
        if fifths is not None:
            info['key_fifths'] = int(fifths)
        if beats is not None and beat_type is not None:
            info['time_sig'] = f'{beats}/{beat_type}'
    except Exception:
        pass
    return info


def convert_to_mxl(
    input_path,
    output_mxl,
    model_path=None,
    use_yolo=True,
    key_fifths=None,
    beats=None,
    beat_type=4,
    tempo=80,
    dpi=300,
    conf=0.25,
    title=None,
    debug=False,
    quiet=False,
):
    """High-level entry point with cached YOLO weights and structured metadata output."""
    if not os.path.exists(input_path):
        raise FileNotFoundError(f'Input file not found: {input_path}')

    out_dir = os.path.dirname(os.path.abspath(output_mxl))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    stream = sys.stderr if quiet else sys.stdout
    with contextlib.redirect_stdout(stream):
        if use_yolo:
            if not model_path or not os.path.exists(model_path):
                raise FileNotFoundError(
                    f'YOLO checkpoint not found: {model_path}. '
                    'Provide --model <path/to/best.pt> or run with --no-yolo.'
                )
            model = _get_cached_model(model_path)
            res = run_yolo(
                input_path, output_mxl, model,
                key_fifths=key_fifths, beats=beats, beat_type=beat_type,
                tempo=tempo, dpi=dpi, title=title, debug=debug, conf=conf,
            )
            mode_used = 'yolo+cv'
        else:
            res = run_cv(
                input_path, output_mxl,
                key_fifths=0 if key_fifths is None else int(key_fifths),
                beats=4 if beats is None else float(beats),
                beat_type=int(beat_type),
                tempo=int(tempo), dpi=int(dpi), title=title, debug=debug,
            )
            mode_used = 'cv'

    if not res or not os.path.exists(output_mxl):
        return {'ok': False, 'output_mxl': None, 'mode': mode_used, 'error': 'Failed to generate .mxl'}

    out = {'ok': True, 'output_mxl': os.path.abspath(output_mxl), 'mode': mode_used}
    out.update(_inspect_mxl(output_mxl))
    return out


def main(default_model=None):
    """CLI entry point for the Piano OMR pipeline."""
    model_default = default_model or os.path.join('weights', 'best.pt')
    p = argparse.ArgumentParser(description='Piano OMR pipeline: PDF or sheet image -> .mxl')
    p.add_argument('input', help='Input file (.pdf, .png, .jpg)')
    p.add_argument('output', help='Output file (.mxl)')
    p.add_argument('--model', default=model_default, help='Path to YOLO .pt checkpoint (default: weights/best.pt)')
    p.add_argument('--no-yolo', action='store_true', help='Run pure-CV pipeline without YOLO weights')
    p.add_argument('--key', type=int, default=None, help='Key signature in fifths (e.g. -1=F, 4=E)')
    p.add_argument('--beats', type=float, default=None, help='Time signature numerator (e.g. 3 for 3/4)')
    p.add_argument('--beat-type', type=int, default=4, help='Time signature denominator (default: 4)')
    p.add_argument('--tempo', type=int, default=80, help='Tempo BPM (default: 80)')
    p.add_argument('--dpi', type=int, default=300, help='PDF rendering DPI (default: 300)')
    p.add_argument('--conf', type=float, default=0.25, help='YOLO confidence threshold (default: 0.25)')
    p.add_argument('--title', default=None, help='MusicXML work title')
    p.add_argument('--debug', action='store_true', help='Save *_overlay.png visualization')
    p.add_argument('--json', action='store_true', help='Print single-line JSON result to stdout')
    args = p.parse_args()

    try:
        info = convert_to_mxl(
            args.input, args.output,
            model_path=args.model, use_yolo=not args.no_yolo,
            key_fifths=args.key, beats=args.beats, beat_type=args.beat_type,
            tempo=args.tempo, dpi=args.dpi, conf=args.conf,
            title=args.title, debug=args.debug, quiet=args.json,
        )
        if args.json:
            print(json.dumps(info, ensure_ascii=False))
        if not info.get('ok'):
            sys.exit(1)
    except Exception as exc:
        if args.json:
            print(json.dumps({'ok': False, 'error': str(exc)}, ensure_ascii=False))
        else:
            print(f'ERROR: {exc}', file=sys.stderr)
        sys.exit(1)
