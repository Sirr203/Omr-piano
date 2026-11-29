# Piano OMR — Scale-Invariant Hybrid YOLOv8 + CV Pipeline (`PDF / Image -> .mxl`)

An end-to-end Optical Music Recognition (OMR) system converting piano sheet music (**multi-page PDFs or images**) directly into valid compressed **MusicXML (`.mxl`)** without external engines like Audiveris or oemer.

By pairing **scale-normalized tiled YOLOv8s (`Sp = 20px`)** for dense symbol localization with **deterministic Computer Vision geometry** for staff lines, grand-staff barlines, and slanted-beam rhythm tracing, the pipeline improves validation `mAP@50-95` from **0.501 → 0.956** over full-page baseline training and reaches **100% (`32/32`)** exact-beat measures on real piano scores.

---

## Visual Detection Demo (Beethoven *Moonlight Sonata*, CC-BY-SA 2.5)

<p align="center">
  <img src="assets/moonlight_p12_detail.png" alt="Moonlight Sonata Mov. 3 Presto YOLO+CV Overlay" width="85%"/>
  <br/>
  <em>Dense 16th-note arpeggios, double-sharps (<code>𝄪</code>), ledger-line chords, mid-bar clef changes, and <code>1.</code> volta bracket resilience on Beethoven Op. 27 No. 2 Mov. 3 (<code>m. 58–65</code>).</em>
</p>

<details>
<summary>View full-page overlay on Mov. 1 Adagio (ledger chords, cut-time C|, 4# auto-detection)</summary>
<p align="center">
  <img src="assets/moonlight_p1_overlay.png" alt="Moonlight Sonata Mov. 1 Overlay" width="75%"/>
</p>
</details>

---

## System Architecture

```mermaid
flowchart LR
    A["PDF / PNG / JPG"] --> B["PDF Rasterizer\n(pdftoppm / PyMuPDF / WinRT)"]
    B --> C["DP Staff & Grand-Staff Detector\n(Extracts Sp + x_left..x_right)"]
    C --> D["Sp=20 Tiled YOLOv8s (27 cls)\n800x800 tiles + IoMin NMS"]
    C --> E["Smart Staff Removal +\nCV Fallback (Dots / Barlines)"]
    D --> F["Pitch & Measure Binder\n(Clefs, Key Sig, Accidentals)"]
    E --> F
    F --> G["Rhythm Engine\n(Stem Tracing + Slanted Beam Ink Coverage)"]
    G --> H["MusicXML 3.1 Builder\n(.mxl ZIP Container)"]
```

### Core Engineering Highlights
- **Solved Small-Object & `max_det=300` Failure Mode**: Full-page `1280px` training clipped dense sheets (`up to 2,355 objects/page` in DeepScores val) and shrunk noteheads to `~9px`. Rescaling every score dynamically so inter-line spacing `Sp = 20px` and sliding `800×800` tiles (`200px` overlap) keeps notehead geometry scale-invariant across any DPI or page size.
- **Focused Taxonomy Pruning (`168 → 27 classes`)**: Pruned unboxable geometric structures (`ledgerLine` had `Recall = 0` across `14,097` instances) and merged `OnLine`/`InSpace` notehead duplicates so YOLO focuses purely on local glyphs while CV resolves line geometry.
- **Dynamic Programming Staff Grouping**: Replaces brittle greedy 5-line clustering with 1D DP over candidate spans + framing-barline gap verification (`25/25` PDF test pages accurate even with volta brackets and thick beams).
- **Direct Stem & Beam Ink Coverage**: Rather than relying on noisy beam bounding boxes, slanted lines between adjacent stem tips sample foreground ink after `smart_remove_staff_lines` to separate 8th/16th/32nd/64th beams and dotted-16th beamlet stubs.

---

## Baseline V1 → V2 Ablation & Real-Score Benchmarks

### Validation Results (`DeepScores_V2_Dense` Piano Subset — `177` Val Pages / `4,032` Val Tiles)

| Model Variant | Input Strategy | Classes | Precision | Recall | mAP@50 | mAP@50-95 | Notebook |
|---|---|---|---:|---:|---:|---:|---|
| **Baseline V1** (`max_det=300`, Ep. 150) | Full page `1280px` | 168 | 0.794 | 0.684 | 0.718 | 0.475 | [01_train_baseline_v1](notebooks/01_train_baseline_v1.ipynb) |
| **Baseline V1** (`max_det=2355`, Ep. 150) | Full page `1280px` | 168 | 0.809 | 0.688 | 0.725 | 0.501 | [01_train_baseline_v1](notebooks/01_train_baseline_v1.ipynb) |
| **V2 Sp-Normalized Tiled** (Ep. 34) | `Sp=20` tiled `800×800` | **27** | **0.986** | **0.991** | **0.998** | **0.956** | [02_train_v2_sp20_tiled](notebooks/02_train_v2_sp20_tiled.ipynb) |

<p align="center">
  <img src="assets/v2_training_curve.png" alt="V1 vs V2 Training Curve (Epochs 1-34)" width="88%"/>
</p>

### End-to-End Evaluation on Real Sheet PDFs (V2 Epoch 34 `best.pt`, Local Inference)

| Score | Auto Header Inference | YOLO Noteheads / CV Extra | Exact-Beat Measures | Key Highlights |
|---|---|---|---:|---|
| *Ode to Joy* (`4/4`) | `fifths=0`, `4/4` | `103` / `0` | **32 / 32 (100%)** | Zero duplicated tile-border chords after `IoMin` NMS |
| *Happy Birthday* (`3/4`) | `fifths=-1`, `3/4` | `43` / `0` | **14 / 18** (`14/14` full bars) | Resolves 100% of overlapping 2nd-interval bass half chords (+1 pickup, +1 incomplete end bar) |
| *Moonlight Sonata* Mov. 3 p. 12 (`4/4`) | `fifths=4`, `4/4` | `316` / `0` | **21 / 24 (87.5%)** | Captures `4/4` double-sharps (`𝄪`), dense 16ths, volta brackets |

See [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md) and [`docs/EXPERIMENTS.md`](docs/EXPERIMENTS.md) for detailed CV derivations and error breakdowns.

---

## Repository Structure

```text
omr-piano/
├── run_omr.py                          # CLI & Python entry point (--json, --no-yolo, --debug)
├── pyproject.toml                      # Package config & pytest settings
├── requirements.txt
├── src/omr_piano/
│   ├── staff_detect.py                 # Scale-invariant DP staff & grand-staff detection
│   ├── symbol_detect.py                # Smart staff removal, hollow/solid/dot/accidental CV & barlines
│   ├── rhythm_engine.py                # Sp-normalized stem tracing, direct beam coverage, flags, chords
│   ├── yolo_inference.py               # Sp=20 tiled YOLO inference + IoMin NMS + header inference
│   ├── mxl_exporter.py                 # MusicXML 3.1 generator + strict ZIP .mxl packager
│   └── pipeline.py                     # End-to-end hybrid/CV orchestrator + PDF loaders
├── notebooks/
│   ├── 01_train_baseline_v1.ipynb      # V1 168-class full-page baseline training & eval logs
│   └── 02_train_v2_sp20_tiled.ipynb    # V2 Sp=20 tiled training with Colab multi-account resume
├── docs/
│   ├── ARCHITECTURE.md
│   └── EXPERIMENTS.md
├── assets/                             # CC-BY-SA 2.5 demo overlays
└── tests/
    └── test_pipeline.py                # Unit & synthetic score end-to-end pytest suite
```

---

## Quickstart

### 1. Installation
```bash
git clone https://github.com/Sirr203/Omr-piano.git
cd Omr-piano
pip install -r requirements.txt
```
- **PDF support**: Windows 10/11 uses built-in `Windows.Data.Pdf` automatically. On Linux/macOS, install `poppler-utils` (`pdftoppm`) or `pip install pymupdf`.
- **Pretrained Checkpoint**: Download the stripped V2 `best.pt` (`22.6 MB`) from [GitHub Releases](https://github.com/Sirr203/Omr-piano/releases) and place it at `weights/best.pt` (or pass `--model path/to/best.pt`). Checkpoints are excluded from Git tracking via `.gitignore`.

### 2. Run Inference (CLI)
```bash
# Hybrid YOLO + CV mode (auto-detects key, time signature, clefs)
python run_omr.py input_sheet.pdf output.mxl --model weights/best.pt --debug

# JSON output for app/backend integration
python run_omr.py input_sheet.pdf output.mxl --model weights/best.pt --json

# Pure-CV fallback mode (no GPU / no PyTorch weights needed)
python run_omr.py input_sheet.png output.mxl --no-yolo --key -1 --beats 3
```

### 3. Python API
```python
from omr_piano import convert_to_mxl

result = convert_to_mxl("score.pdf", "score.mxl", model_path="weights/best.pt")
print(result)
# {'ok': True, 'output_mxl': '.../score.mxl', 'mode': 'yolo+cv', 'measures': 16, 'key_fifths': 0, 'time_sig': '4/4'}
```

### 4. Run Tests
```bash
pip install pytest
pytest -v
```

---

## Licensing & Attribution

- Pipeline source code is released under the **MIT License** ([`LICENSE`](LICENSE)).
- YOLOv8 runtime dependency (`ultralytics`) is licensed under **AGPL-3.0**; verify compliance for commercial deployments.
- Visual demo images in `assets/` are rendered from Beethoven's Piano Sonata No. 14 Op. 27 No. 2 (*Moonlight*, LilyPond engraving, Copyright © 2007), licensed under **Creative Commons Attribution-ShareAlike 2.5 (CC-BY-SA 2.5)**.
