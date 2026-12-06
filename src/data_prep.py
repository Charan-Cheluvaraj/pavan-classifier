"""Download and prepare the Quick, Draw! Cat vs Dog 28x28 grayscale dataset."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import requests
from PIL import Image
from sklearn.model_selection import train_test_split

URLS = {
    "cat": "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/cat.npy",
    "dog": "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/dog.npy",
}

SAMPLES_PER_CLASS = 10_000
SEED = 42

ROOT_DIR = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT_DIR / "data" / "raw"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
DEMO_DIR = ROOT_DIR / "demo_samples"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"


def download_file(url: str, dest: Path, chunk_size: int = 1024 * 1024) -> None:
    """Download a file using streaming HTTP GET, skipping if it already exists."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        print(f"Skipping download (already exists): {dest}")
        return

    print(f"Downloading {url} -> {dest} ...")
    tmp_dest = dest.with_suffix(dest.suffix + ".part")
    with requests.get(url, stream=True, timeout=60) as resp:
        resp.raise_for_status()
        with open(tmp_dest, "wb") as f:
            for chunk in resp.iter_content(chunk_size=chunk_size):
                if chunk:
                    f.write(chunk)
    tmp_dest.replace(dest)
    print(f"Downloaded {dest} ({dest.stat().st_size / (1024 * 1024):.2f} MB)")


def load_and_sample(path: Path, n_samples: int, seed: int) -> np.ndarray:
    """Load a Quick, Draw! .npy bitmap file, shuffle with seed, and return (n_samples, 28, 28) uint8."""
    data = np.load(path)
    rng = np.random.default_rng(seed)
    indices = rng.permutation(len(data))[:n_samples]
    sampled = data[indices].reshape(-1, 28, 28).astype(np.uint8)
    return sampled


def save_demo_samples(X_test: np.ndarray, y_test: np.ndarray, out_dir: Path) -> None:
    """Save 5 cat and 5 dog 28x28 PNG images strictly from X_test into demo_samples/."""
    out_dir.mkdir(parents=True, exist_ok=True)
    cat_indices = np.where(y_test == 0)[0][:5]
    dog_indices = np.where(y_test == 1)[0][:5]

    for i, idx in enumerate(cat_indices, start=1):
        Image.fromarray(X_test[idx], mode="L").save(out_dir / f"cat_{i:02d}.png")
    for i, idx in enumerate(dog_indices, start=1):
        Image.fromarray(X_test[idx], mode="L").save(out_dir / f"dog_{i:02d}.png")


def save_sample_grid(X_train: np.ndarray, y_train: np.ndarray, out_path: Path, seed: int) -> None:
    """Save a 4x4 grid of 8 random cats and 8 random dogs from X_train."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    cat_idx = rng.choice(np.where(y_train == 0)[0], size=8, replace=False)
    dog_idx = rng.choice(np.where(y_train == 1)[0], size=8, replace=False)

    chosen = [(idx, "Cat") for idx in cat_idx] + [(idx, "Dog") for idx in dog_idx]

    fig, axes = plt.subplots(4, 4, figsize=(8, 8))
    for ax, (idx, label) in zip(axes.flat, chosen):
        ax.imshow(X_train[idx], cmap="gray", vmin=0, vmax=255)
        ax.set_title(label, fontsize=10)
        ax.axis("off")

    plt.suptitle("Quick, Draw! Training Samples (8 Cats, 8 Dogs)", fontsize=12)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def main() -> None:
    cat_path = RAW_DIR / "cat.npy"
    dog_path = RAW_DIR / "dog.npy"

    download_file(URLS["cat"], cat_path)
    download_file(URLS["dog"], dog_path)

    X_cat = load_and_sample(cat_path, SAMPLES_PER_CLASS, SEED)
    X_dog = load_and_sample(dog_path, SAMPLES_PER_CLASS, SEED)

    y_cat = np.zeros(SAMPLES_PER_CLASS, dtype=np.int64)
    y_dog = np.ones(SAMPLES_PER_CLASS, dtype=np.int64)

    X = np.concatenate([X_cat, X_dog], axis=0)
    y = np.concatenate([y_cat, y_dog], axis=0)

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=SEED
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=SEED
    )

    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    splits_path = PROCESSED_DIR / "splits.npz"
    np.savez(
        splits_path,
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
    )

    save_demo_samples(X_test, y_test, DEMO_DIR)
    save_sample_grid(X_train, y_train, FIGURES_DIR / "dataset_samples.png", SEED)

    print(f"Saved splits to {splits_path} ({splits_path.stat().st_size / (1024 * 1024):.2f} MB)")
    print(f"Train: {X_train.shape}, counts={np.bincount(y_train).tolist()}")
    print(f"Val:   {X_val.shape}, counts={np.bincount(y_val).tolist()}")
    print(f"Test:  {X_test.shape}, counts={np.bincount(y_test).tolist()}")


if __name__ == "__main__":
    main()

