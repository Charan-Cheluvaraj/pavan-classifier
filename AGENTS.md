# Project Rules — Hand-Drawn Cat vs Dog Sketch Classifier

These rules are strict and apply to all phases of development:

1. **Python `.py` scripts only.** Never create Jupyter notebooks (`.ipynb`).
2. **Dataset:** Google Quick, Draw! `28x28` grayscale `.npy` bitmaps (`cat.npy` and `dog.npy`, 10,000 samples per class, white strokes on a black background).
3. **Model:** Lightweight 3-block Custom CNN in PyTorch (~1–2 MB saved weights). Do NOT use ResNet18 or pretrained models.
4. **Preprocessing (`src/preprocessing.py`):** Intentionally simple (grayscale conversion -> resize to `28x28` -> normalize to `[0.0, 1.0]`). Do NOT add complex paper-photo illumination cleanup or adaptive thresholding, because part of the academic evaluation is demonstrating domain shift / overfitting when real hand-drawn sketches are fed to a dataset-trained CNN.
5. **Fast dev run & Windows DataLoader stability:** All training and evaluation scripts must support `--fast-dev-run` (100 samples, 1 epoch) and use `num_workers=0` in PyTorch `DataLoader`s by default.
6. **Strict data split hygiene:** Never leak test data into training or validation.
7. **Verification:** Run `pytest` before marking any phase complete.
