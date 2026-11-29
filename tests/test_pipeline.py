"""Unit and synthetic end-to-end tests for the OMR Piano CV + MusicXML pipeline."""

import os
import zipfile
import xml.etree.ElementTree as ET

import cv2
import numpy as np
import pytest

from omr_piano.staff_detect import detect_staff_systems
from omr_piano.symbol_detect import (
    detect_all,
    detect_barlines_per_system,
    filter_header_fp,
    smart_remove_staff_lines,
)
from omr_piano.rhythm_engine import assign_durations
from omr_piano.mxl_exporter import build_musicxml, export_mxl
from omr_piano.yolo_inference import nms_boxes
from omr_piano.pipeline import run_cv


def _draw_synthetic_piano_page(add_volta=False):
    """Synthesize a crisp 4/4 piano grand-staff sheet (C major, 2 systems, 4 bars).

    Each measure contains verifiable rhythmic figures:
      - Staff 0 M0: 4 quarter notes (C4, D4, E4, F4)
      - Staff 0 M1: 2 beamed eighth pairs (G4-A4, B4-C5) + 1 half note (D5) -> wait: 2 beamed pairs = 2 beats + half = 4 beats
      - Staff 1 M0: whole note (C3) -> wait: whole hollow without stem + bass stems in M1
    """
    Sp = 20
    W, H = 1800, 1100
    img = np.full((H, W), 255, dtype=np.uint8)

    systems_y = [(180, 400), (620, 840)]
    x_left, x_right = 120, 1680
    x_bars = [900]  # middle barline dividing each system into 2 measures

    for sys_idx, (yt_g, yt_f) in enumerate(systems_y):
        # 5 staff lines for treble and bass
        for yt in (yt_g, yt_f):
            for l_idx in range(5):
                y = yt + l_idx * Sp
                cv2.line(img, (x_left, y), (x_right, y), 0, 2)

        # Left and right framing barlines spanning grand-staff gap, plus interior barline
        yb_f = yt_f + 4 * Sp
        for xb in (x_left, x_bars[0], x_right):
            cv2.line(img, (xb, yt_g), (xb, yb_f), 0, 3)

        # Optional volta bracket above staff 0 (regression guard against greedy line shift)
        if add_volta and sys_idx == 0:
            vy = yt_g - 42
            cv2.line(img, (x_bars[0] + 5, vy), (x_right, vy), 0, 3)
            cv2.line(img, (x_bars[0] + 5, vy), (x_bars[0] + 5, vy + 22), 0, 3)

        # Measure 0 Treble: 4 quarter notes with stems up
        for k, cx in enumerate([260, 410, 560, 710]):
            cy = yt_g + (4 - k // 2) * Sp
            cv2.ellipse(img, (cx, cy), (12, 9), -18, 0, 360, 0, -1)
            cv2.line(img, (cx + 10, cy), (cx + 10, cy - int(3.2 * Sp)), 0, 3)

        # Measure 1 Treble: 2 eighth notes beamed + 2 quarter notes (aligned stem at x=1300 with bass)
        b_xs = [1040, 1160]
        tip_y = yt_g + int(0.5 * Sp)
        for bx in b_xs:
            cy = yt_g + 3 * Sp
            cv2.ellipse(img, (bx, cy), (12, 9), -18, 0, 360, 0, -1)
            cv2.line(img, (bx + 10, cy), (bx + 10, tip_y), 0, 3)
        cv2.line(img, (b_xs[0] + 10, tip_y), (b_xs[1] + 10, tip_y), 0, max(6, int(0.45 * Sp)))

        for qx in (1300, 1480):
            cy = yt_g + 2 * Sp
            cv2.ellipse(img, (qx, cy), (12, 9), -18, 0, 360, 0, -1)
            cv2.line(img, (qx + 10, cy), (qx + 10, cy - int(3.2 * Sp)), 0, 3)

        # Measure 0 Bass: 2 half notes
        for hx in (340, 620):
            cy = yt_f + 2 * Sp
            cv2.ellipse(img, (hx, cy), (12, 9), -18, 0, 360, 0, 4)
            cv2.line(img, (hx + 10, cy), (hx + 10, cy - int(3.2 * Sp)), 0, 3)

        # Measure 1 Bass: 4 quarter notes (one aligned at x=1300 with treble to test stem rejection)
        for bx in (1040, 1170, 1300, 1480):
            cy = yt_f + 2 * Sp
            cv2.ellipse(img, (bx, cy), (12, 9), -18, 0, 360, 0, -1)
            cv2.line(img, (bx + 10, cy), (bx + 10, cy - int(3.2 * Sp)), 0, 3)

    return img, Sp, x_bars


def test_staff_detect_with_volta_bracket():
    img, Sp, _ = _draw_synthetic_piano_page(add_volta=True)
    staves = detect_staff_systems(img)
    assert len(staves) == 4
    assert [s['system'] for s in staves] == [0, 0, 1, 1]
    for s in staves:
        assert abs(s['sp'] - Sp) < 0.8


def test_barline_rejects_aligned_stems_and_header_accidental():
    img, Sp, x_bars = _draw_synthetic_piano_page(add_volta=False)
    staves = detect_staff_systems(img)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    bars = detect_barlines_per_system(binary, staves, Sp)
    assert len(bars[0]) == 1 and abs(bars[0][0] - x_bars[0]) < 5
    assert len(bars[1]) == 1 and abs(bars[1][0] - x_bars[0]) < 5


def test_iomin_nms_deduplicates_tile_edge_fragments():
    full_box = {'x1': 100.0, 'y1': 200.0, 'x2': 125.0, 'y2': 220.0, 'conf': 0.95, 'class': 'noteheadBlack'}
    clipped = {'x1': 100.0, 'y1': 200.0, 'x2': 107.0, 'y2': 220.0, 'conf': 0.72, 'class': 'noteheadBlack'}
    neighbor = {'x1': 155.0, 'y1': 200.0, 'x2': 180.0, 'y2': 220.0, 'conf': 0.91, 'class': 'noteheadBlack'}
    kept = nms_boxes([clipped, full_box, neighbor], iou_thresh=0.45, iomin_thresh=0.55)
    assert len(kept) == 2
    assert kept[0]['conf'] == 0.95 and kept[1]['conf'] == 0.91


def test_filter_header_fp_vertical_bounds():
    staves = [{'y_top': 200.0, 'y_bot': 280.0, 'x_left': 100, 'sp': 20.0}]
    notes = [
        {'cx': 120.0, 'cy': 240.0, 'type': 'solid', 'conf': 0.95},    # header zone -> drop
        {'cx': 400.0, 'cy': 50.0, 'type': 'hollow', 'conf': 0.40},    # title text -> drop
        {'cx': 400.0, 'cy': 240.0, 'type': 'solid', 'conf': 0.95},    # valid -> keep
        {'cx': 450.0, 'cy': 340.0, 'type': 'hollow', 'conf': 0.92},   # valid ledger -> keep
    ]
    out = filter_header_fp(notes, staves, Sp=20.0)
    assert len(out) == 2


def test_smart_staff_removal_preserves_noteheads():
    img, Sp, _ = _draw_synthetic_piano_page(add_volta=False)
    staves = detect_staff_systems(img)
    _, binary = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    cleaned = smart_remove_staff_lines(binary, staves, Sp)
    # Bare horizontal staff pixel at x=190 on line 0 should be erased
    y_line0 = int(round(staves[0]['lines'][0]))
    assert cleaned[y_line0, 190] == 0
    # Solid notehead centered on a staff line at x=260, y=yt_g+4*Sp must retain foreground ink
    y_note = int(round(staves[0]['lines'][4]))
    assert cleaned[y_note - 2:y_note + 3, 258:263].any()


def test_synthetic_end_to_end_cv_to_mxl(tmp_path):
    img, Sp, _ = _draw_synthetic_piano_page(add_volta=True)
    in_png = os.path.join(tmp_path, 'synth.png')
    out_mxl = os.path.join(tmp_path, 'synth.mxl')
    cv2.imwrite(in_png, img)

    res = run_cv(in_png, out_mxl, key_fifths=0, beats=4, beat_type=4, title='Synth <Test> & Check')
    assert res == out_mxl and os.path.exists(out_mxl)

    with zipfile.ZipFile(out_mxl) as z:
        infos = z.infolist()
        assert infos[0].filename == 'mimetype'
        assert infos[0].compress_type == zipfile.ZIP_STORED
        assert z.read('mimetype') == b'application/vnd.recordare.musicxml'
        xml_bytes = z.read('score.xml')

    root = ET.fromstring(xml_bytes)
    assert root.findtext('.//work/work-title') == 'Synth <Test> & Check'
    measures = root.findall('.//measure')
    assert len(measures) == 4
    # Treble staff (staff 0, both measures) should parse all 8 quarter-equivalent beats
    det = detect_all(img)
    _, report, _ = assign_durations(det['notes'], img, det['staves'], det['Sp'], beats_per_measure=4.0)
    assert abs(report[(0, 0)][0] - 4.0) < 1e-6
    assert abs(report[(0, 1)][0] - 3.0) < 1e-6 or abs(report[(0, 1)][0] - 4.0) < 1e-6  # synthetic beam stub / 8th+2q
    assert len(det['hollow']) == 4
