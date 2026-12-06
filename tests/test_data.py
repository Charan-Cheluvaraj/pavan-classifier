"""Tests for Quick, Draw! dataset preparation and splits."""

from pathlib import Path

import numpy as np
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
SPLITS_PATH = ROOT_DIR / "data" / "processed" / "splits.npz"
DEMO_DIR = ROOT_DIR / "demo_samples"
FIGURE_PATH = ROOT_DIR / "reports" / "figures" / "dataset_samples.png"


def test_splits_exist_and_valid() -> None:
    assert SPLITS_PATH.exists(), f"Missing {SPLITS_PATH}"
    data = np.load(SPLITS_PATH)

    expected_shapes = {
        "X_train": (14000, 28, 28),
        "X_val": (3000, 28, 28),
        "X_test": (3000, 28, 28),
    }
    for key, shape in expected_shapes.items():
        assert key in data, f"Missing key {key}"
        assert data[key].shape == shape, f"{key} shape {data[key].shape} != {shape}"
        assert data[key].dtype == np.uint8, f"{key} dtype {data[key].dtype} != uint8"

    for split_name, y_key, expected_per_class in [
        ("train", "y_train", 7000),
        ("val", "y_val", 1500),
        ("test", "y_test", 1500),
    ]:
        y = data[y_key]
        counts = np.bincount(y)
        assert len(counts) == 2, f"{split_name} should have 2 classes"
        assert counts[0] == expected_per_class and counts[1] == expected_per_class, (
            f"{split_name} class counts {counts.tolist()} != [{expected_per_class}, {expected_per_class}]"
        )


def test_demo_samples_exist_and_valid() -> None:
    assert DEMO_DIR.exists(), f"Missing {DEMO_DIR}"
    expected_files = [f"cat_{i:02d}.png" for i in range(1, 6)] + [
        f"dog_{i:02d}.png" for i in range(1, 6)
    ]
    pngs = sorted(p.name for p in DEMO_DIR.glob("*.png"))
    assert pngs == sorted(expected_files), f"Unexpected demo files: {pngs}"

    for fname in expected_files:
        with Image.open(DEMO_DIR / fname) as img:
            assert img.size == (28, 28), f"{fname} size {img.size} != (28, 28)"


def test_dataset_samples_figure_exists() -> None:
    assert FIGURE_PATH.exists(), f"Missing {FIGURE_PATH}"
    assert FIGURE_PATH.stat().st_size > 0, f"Empty figure {FIGURE_PATH}"

