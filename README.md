# Hand-Drawn Cat vs Dog Sketch Classifier

A lightweight, clone-and-run PyTorch sketch classifier trained on Google **Quick, Draw!** `28x28` grayscale bitmaps (`cat.npy` and `dog.npy`, 10,000 samples per class), paired with an interactive Gradio web demo that visualizes both the prediction and the exact `28x28` input seen by the CNN.

## Model Overview & Architecture

- **Architecture:** 3-block Custom CNN (`SketchCNN` in [src/model.py](src/model.py))
  - Block 1: `Conv2d(1 → 32, 3×3)` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`
  - Block 2: `Conv2d(32 → 64, 3×3)` + `BatchNorm2d` + `ReLU` + `MaxPool2d(2)`
  - Block 3: `Conv2d(64 → 128, 3×3)` + `BatchNorm2d` + `ReLU` + `AdaptiveAvgPool2d(1×1)`
  - Classifier Head: `Flatten` → `Dropout(0.3)` → `Linear(128 → 64)` → `ReLU` → `Linear(64 → 1)`
- **Parameters:** `101,441`
- **Saved Weights:** [models/best_model.pt](models/best_model.pt) (`406.7 KB` / `0.397 MB`, CPU-compatible `state_dict`)
- **Splits:** Stratified 70% Train (`14,000`) / 15% Val (`3,000`) / 15% Test (`3,000`)

---

## Quick Start (Clone & Run on CPU)

Because `models/best_model.pt` (`~407 KB`) and `demo_samples/` are committed directly to the repository, **no GPU, CUDA, or dataset download is required** to run the demo.

### Option A: VS Code / Local CPU
```bash
git clone <your-repo-url>
cd "pavan classifier"
python -m venv .venv
# Windows PowerShell: .venv\Scripts\Activate.ps1
# macOS/Linux:        source .venv/bin/activate
pip install -r requirements.txt
python app/gradio_app.py
```
Open `http://127.0.0.1:7860` in your browser and click any sample in `demo_samples/` or upload a sketch.

### Option B: Google Colab (CPU)
```python
!git clone <your-repo-url>
%cd "pavan classifier"
!pip install -q -r requirements.txt
!python app/gradio_app.py --share
```
Click the generated public `gradio.live` link.

---

## Reproducing Data Prep, Training, Evaluation, and Tests

```bash
python src/data_prep.py       # Downloads Quick, Draw! cat.npy & dog.npy and builds splits.npz
python src/train.py           # Trains SketchCNN (supports --fast-dev-run)
python src/evaluate.py        # Evaluates on 3,000 unseen test samples (supports --fast-dev-run)
pytest -v                     # Runs all unit and integration tests
```

---

## Evaluation Results (Quick, Draw! Held-Out Test Set, `N = 3,000`)

| Metric | Score |
| --- | --- |
| **Accuracy** | `87.20%` |
| **Precision** | `82.14%` |
| **Recall** | `95.07%` |
| **F1-score** | `88.13%` |
| **ROC-AUC** | `95.09%` |

### Visual Reports
- [Dataset Samples Grid](reports/figures/dataset_samples.png)
- [Training & Validation Curves](reports/figures/training_curves.png)
- [Test Confusion Matrix](reports/figures/confusion_matrix.png)
- [Test ROC Curve](reports/figures/roc_curve.png)

---

## Why Real Hand-Drawn Sketches Fail (Domain Shift & Overfitting)

Although `SketchCNN` achieves **87.20%** accuracy and **95.09%** ROC-AUC on held-out Quick, Draw! test sketches, accuracy drops significantly on real camera photos or mouse-drawn sketches with different styles. This project intentionally preserves simple preprocessing (`grayscale → 28×28 resize → [0, 1] normalization`) in [src/preprocessing.py](src/preprocessing.py) to demonstrate three key failure modes:

1. **Distribution & Polarity Mismatch:** Quick, Draw! bitmaps are **white strokes on a pure black background** (`0` background, `255` stroke), whereas paper photos or default white-canvas drawings have **dark strokes on a light/textured background** (`~200–255` background). Without domain-specific inversion and background cleanup, activation maps are dominated by background brightness.
2. **Dataset-Style Overfitting:** Quick, Draw! sketches are drawn in under 20 seconds with mouse/touchscreen strokes centered and normalized to a uniform bounding box. Real hand-drawn sketches vary in framing, stroke thickness, shading, and paper lighting/shadows.
3. **28×28 Resolution Loss:** Downsampling high-resolution photos or fine pencil drawings directly to `28×28` blurs thin lines and erases subtle facial features (whiskers, ear shape, snout proportions), making cats and dogs visually ambiguous—visible directly in the Gradio **"What the CNN Actually Sees"** panel.

