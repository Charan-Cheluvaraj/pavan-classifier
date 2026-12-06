"""Tests for preprocessing and SketchCNN model."""

from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.model import SketchCNN, load_model
from src.preprocessing import preprocess_image


def test_preprocess_image_rgb_and_grayscale() -> None:
    rgb_arr = np.random.randint(0, 256, size=(120, 160, 3), dtype=np.uint8)
    rgb_img = Image.fromarray(rgb_arr, mode="RGB")
    t_rgb = preprocess_image(rgb_img)

    assert t_rgb.shape == (1, 28, 28)
    assert t_rgb.dtype == torch.float32
    assert float(t_rgb.min()) >= 0.0 and float(t_rgb.max()) <= 1.0

    gray_arr = np.random.randint(0, 256, size=(64, 64), dtype=np.uint8)
    t_gray = preprocess_image(gray_arr)

    assert t_gray.shape == (1, 28, 28)
    assert t_gray.dtype == torch.float32
    assert float(t_gray.min()) >= 0.0 and float(t_gray.max()) <= 1.0


def test_sketch_cnn_forward_shape() -> None:
    model = SketchCNN()
    model.eval()
    x = torch.randn(4, 1, 28, 28)
    with torch.no_grad():
        out = model(x)
    assert out.shape == (4, 1)


def test_save_and_load_model_weights_only(tmp_path: Path) -> None:
    model = SketchCNN()
    model.eval()
    x = torch.randn(2, 1, 28, 28)
    with torch.no_grad():
        expected = model(x)

    weights_path = tmp_path / "test_weights.pt"
    torch.save(model.state_dict(), weights_path)

    loaded = load_model(weights_path, device="cpu")
    with torch.no_grad():
        actual = loaded(x)

    assert torch.allclose(expected, actual, atol=1e-6)

