# Experiments, Failure Analysis & Benchmarks

## 1. Dataset Preparation (`DeepScores_V2_Dense`)

All models were trained on the piano repertoire subset of `DeepScores_V2_Dense` filtered strictly to pages containing `brace` grand-staff annotations:
- **Pages**: `1,362 -> 767` piano train pages, `352 -> 177` piano validation pages.
- **V2 Tiled Dataset**: Pages normalized to `Sp = 20px` and sliced into `800x800` tiles (`200px` overlap, stride `600px`), producing `17,147` unique training tiles (`27,391` entries after `2x`/`3x` oversampling for rare `noteheadHalf`/`noteheadWhole` tiles) and `4,032` validation tiles (`113,309` object instances).
- **27 Focused Classes**: Merged `OnLine`/`InSpace` notehead variants (`noteheadBlack`, `noteheadHalf`, `noteheadWhole`), clefs (`clefG`, `clefF`), key signatures (`keySharp`, `keyFlat`, `keyNatural`), accidentals (`Sharp`, `Flat`, `Natural`, `DoubleSharp`, `DoubleFlat`), time signatures (`2`, `3`, `4`, `6`, `8`, `Common`, `CutCommon`), rests (`Whole` through `32nd`), and `augmentationDot`. Removed geometric lines/curves (`ledgerLine`, `stem`, `beam`, `tie`, `slur`) better handled by CV geometry.

## 2. Model Ablation: Baseline V1 vs. Sp-Normalized V2

| Configuration | Image Strategy | Classes | Epochs | Val Precision | Val Recall | mAP@50 | mAP@50-95 |
|---|---|---|---|---|---|---|---|
| **Baseline V1** (`train_v2_fliplr_fixed`, `max_det=300`) | Full page `1280px` | 168 | 150 | 0.794 | 0.684 | 0.718 | 0.475 |
| **Baseline V1** (eval `max_det=2355`) | Full page `1280px` | 168 | 150 | 0.809 | 0.688 | 0.725 | 0.501 |
| **V2 Sp-Normalized Tiled** (`train_v3_sp20_tiled`) | `Sp=20` tiled `800x800` | 27 | 15 | 0.982 | 0.990 | 0.996 | 0.943 |
| **V2 Sp-Normalized Tiled** (`train_v3_sp20_tiled`, final) | `Sp=20` tiled `800x800` | 27 | 34 | **0.986** | **0.991** | **0.998** | **0.956** |

*At Epoch 34 (`train_v3_sp20_tiled`), validation losses continued improving monotonically (`val/box_loss = 0.275`, `val/cls_loss = 0.148`, `mAP@50 = 0.9975`, `mAP@50-95 = 0.9561`). Training hardware: Google Colab free-tier Tesla T4 (`14.9 GiB` VRAM), YOLOv8s (`batch=12`, `cos_lr=True`, horizontal/vertical flips and random erasing disabled).*

### Root Causes Diagnosed in Baseline V1
1. **Density Saturation (`max_det=300`)**: Piano pages in `DeepScores_V2_Dense` validation contain up to `2,355` symbols per page, silently capping recall under YOLO's default `300` ceiling.
2. **Axis-Aligned Thin-Line Collapse**: `ledgerLine` (`14,097` validation instances) yielded `Recall = 0.0` (`mAP@50 = 0.000135`), dragging down global metrics and wasting head capacity.
3. **Small-Object Downscaling**: Shrinking large engraved sheets to `1280px` compressed noteheads to `~9-10px`, blurring chord intervals and 16th-note runs.

## 3. End-to-End Pipeline Evaluation on Real Sheet PDFs

Evaluated locally using the V2 Epoch 34 `best.pt` checkpoint (`conf=0.25`, `dpi=300`) on real engraved piano PDFs spanning two different rendering engines (Chrome/Skia and LilyPond):

| Test Score | Rendering / Style | Key / Time Auto-Detection | Detections (`YOLO` / `CV extra`) | Exact-Beat Measures | Key Observations |
|---|---|---|---|---|---|
| **Ode to Joy** (`1 page`) | Chrome/Skia, 4/4, C major | `fifths=0`, `4/4` | `103` / `0` | **32 / 32 (100%)** | Clean handling of 3-note chords, accidentals (`F#3`, `G#3`, `Bb3`), rests |
| **Happy Birthday** (`1 page`) | Chrome/Skia, 3/4, F major | `fifths=-1`, `3/4` | `43` / `0` | **14 / 18** (`14/14` full bars) | All overlapping 2nd-interval bass half chords (`F3+A3`, `C3+Bb3`) resolved; remaining 4 units are intentional 1-beat pickup & 2-beat final bar |
| **Moonlight Sonata** p. 12 (*Presto*, `1 page`) | LilyPond (CC-BY-SA), 4/4, 4# | `fifths=4`, `4/4` | `316` / `0` | **21 / 24 (87.5%)** | Captures `4/4` double-sharps (`Fx4/Fx5`), dense 16th arpeggios, ledger chords, `1.`/`2.` volta brackets; 3 bars off due to grace notes & mid-bar clef transitions |
| **Moonlight Sonata** p. 1 (*Adagio*, `1 page`) | LilyPond (CC-BY-SA), 2/2, 4# | `fifths=4`, `2/2` | `200` / `1` | **10 / 24** | Captures deep ledger whole-note chords (`G#1`/`C#2`); RH 8th triplets counted as `1.5x` without tuplet ratio inference |
| **Moonlight Sonata** (all `23 pages`) + PDFs | `25 pages` total | — | — | **25 / 25 pages** staff/system detect | Zero broken staves after DP 5-line selector + grand-staff framing-barline grouping |

## 4. Pipeline Fixes Validated Against Real Failure Cases

1. **DP Staff Selector (`staff_detect.py`)**: Fixed `11 / 23` Moonlight *Presto* pages where `1.` volta brackets or long 16th-note beams shifted greedy 5-line grouping out of phase.
2. **Grand-Staff Barline Continuity (`symbol_detect.py`)**: Improved Moonlight p. 12 from `2 / 89` fragmented sub-measures to `21 / 24` true measures by verifying ink continuity across inter-staff gaps (eliminating vertical alignment false positives from RH+LH stems and bass `keyFlat`).
3. **`IoMin` Tile-Edge NMS (`yolo_inference.py`)**: Eliminated duplicated noteheads split along `800x800` tile seams (`Ode to Joy` bar 16 jumped `31/32 -> 32/32`).
4. **Ultralytics Grayscale Squeeze + Native Windows PDF Loader (`staff_detect.py`, `pipeline.py`)**: Fixed `(H, W, 1)` shape crash caused by Ultralytics monkeypatching `cv2.imread`, and added `Windows.Data.Pdf` WinRT rendering fallback alongside `pdftoppm` and `PyMuPDF`.

## 5. Known Limitations & Engineering Roadmap

- **Tuplets**: Beamed triplets/tuplets (e.g., *Moonlight* Mov. 1 RH accompaniment) currently sum as nominal `0.5` eighth notes instead of `1/3` quarter beat until explicit tuplet bracket/`3` digit grouping is added.
- **Mid-Measure Clef Changes & Grace Notes**: Currently initial clef per staff applies across the full system line, and cue-size grace noteheads count toward measure beat totals.
- **Cross-Page Movement Changes**: Auto key/time detection initializes on page 1; multi-movement scores switching meter mid-PDF require explicit `<attributes>` updates per page.
