# System Architecture & Computer Vision Design

`omr-piano` uses a **hybrid deep learning + classical computer vision** architecture: YOLOv8 handles glyph localization and semantic classification (noteheads, clefs, key/time signatures, accidentals, rests, dots), while deterministic Sp-normalized geometry handles structural music rules (staff grids, grand-staff barlines, stem/beam rhythm measurement, and MusicXML assembly).

## 1. Scale Normalization via Inter-Line Spacing (`Sp`)

A core failure mode in OMR is brittle pixel-threshold tuning across scanning resolutions (e.g., 200 DPI vs. 600 DPI renders). Every geometric threshold in `omr_piano` scales dynamically relative to the measured staff inter-line distance `Sp` (`y_line[4] - y_line[0]) / 4.0` extracted per staff:

| Component | Absolute Pixel Failure | Scale-Normalized Parameterization |
|---|---|---|
| Morphological staff isolation | Fixed kernel length misses narrow systems or keeps beams | Horizontal kernel width `max(20, 0.10 * page_width)` |
| Smart staff erasure band | Fixed `±3px` destroys thin beams/stubs at high DPI | Vertical erase radius `max(1, round(0.09 * Sp))` |
| Solid notehead opening | Fixed ellipse merges chords at low DPI | Ellipse `(0.68*Sp) x (0.60*Sp)` |
| Grand-staff barlines | Vertical stems falsely cut bars | Height `2.8*Sp`, per-staff coverage `>=0.85`, gap continuity `>=0.72` |
| YOLO inference input | Multi-scale mismatch across sheet densities | Rescale full image so `Sp -> 20.0px`, crop `800x800` tiles (stride `600px`) |

## 2. Dynamic Programming Staff & Grand-Staff Detection (`staff_detect.py`)

Naive greedy grouping (`take 5 lines with similar gaps`) fails catastrophically whenever a wide horizontal engraving symbol—such as a 1st/2nd ending volta bracket or long double beam—appears immediately above a staff: it consumes `[volta, L1, L2, L3, L4]`, orphaning `L5` and misaligning every subsequent staff on the page.

`detect_staff_systems()` solves this via:
1. Generating candidate 5-line tuples using **both** neighbor intervals and 4-space spans `(line[i+4..i+6] - line[i]) / 4.0`, tolerating up to one beam-broadened staff line.
2. Scoring each valid tuple (`max_gap <= 1.65 * min_gap`, coverage consistency `min_cov >= 0.65 * max_cov`) by coverage quality and regular spacing.
3. Solving **1D Weighted Interval Dynamic Programming** over candidate tuples to pick the globally optimal set of non-overlapping staves.
4. Grouping staves into piano grand-staff systems by probing vertical framing barline continuity across the inter-staff white gap near `x_left`, falling back to gap clustering only on unframed lead sheets.

## 3. Sp=20 Tiled Inference & `IoMin` Boundary NMS (`yolo_inference.py`)

Full-page YOLO inference at `imgsz=1280` compresses dense piano sheets so noteheads shrink below `10px` and pages exceed YOLO's `max_det=300` detection limit.

In V2 (`predict_tiled_sp`), inference rescales every page so `Sp == 20.0px`, slides `800x800` windows (`200px` overlap), and merges boxes cleanly:
- **Interior Boundary Truncation Filter**: Non-dot detections touching interior tile edges with truncated width/height `< 0.55 * Sp` are dropped before merging, since the neighboring overlapping tile captures them intact.
- **`IoMin` + `IoU` Suppression (`nms_boxes`)**: Standard IoU fails when a partially clipped tile-border box overlaps a complete neighbor box (`IoU` drops to `0.15-0.40`). Computing `IoMin = inter / min(area_a, area_b) >= 0.55` suppresses all tile-seam duplicates while keeping stacked 2nd-interval chords intact.

## 4. Smart Staff-Line Removal & Direct Beam Ink Coverage (`symbol_detect.py`, `rhythm_engine.py`)

Instead of masking staff lines unconditionally (which slices horizontal beaming stubs and tangent noteheads on staff lines), `smart_remove_staff_lines()` only erases staff-line segments that have **no ink directly above or below** within a 2px vertical neighborhood.

Rhythm inference (`assign_durations`) traces vertical stems along both sides of each notehead, clusters simultaneous noteheads (including displaced 2nd-interval chords) into onset units, and measures direct ink coverage along slanted scanlines linking adjacent stem tips (`_cov_arr`):
- Coverage `>= 0.90` across all shared samples counts a full shared beam level (`8th`, `16th`, `32nd`, `64th`).
- Leading run lengths from either end (`_lead`) detect partial dotted-16th beamlet stubs without needing unstable YOLO beam/flag boxes.
- Explicit rests detected by YOLO (`restWhole`, `restHalf`, `restQuarter`, `rest8th`, `rest16th`, `rest32nd`, `rest64th`) participate directly in measure beat accounting without synthetic note hallucination.

## 5. Strict MusicXML 3.1 `.mxl` Container (`mxl_exporter.py`)

Compressed `.mxl` readers require strict ZIP entry ordering: entry `[0]` must be `mimetype` stored uncompressed (`ZIP_STORED`) containing `application/vnd.recordare.musicxml`, followed by `META-INF/container.xml` pointing to `score.xml`. `write_mxl()` enforces these container invariants with runtime assertions after packaging.
