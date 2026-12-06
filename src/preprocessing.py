"""Minimal preprocessing for Quick, Draw! and hand-drawn sketch inputs."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
import torch
from PIL import Image

ImageInput = Union[Image.Image, np.ndarray, str, Path]


def preprocess_image(image: ImageInput) -> torch.Tensor:
    """Convert an image to a normalized (1, 28, 28) float32 grayscale tensor in [0.0, 1.0]."""
    if isinstance(image, (str, Path)):
        pil_img = Image.open(image)
    elif isinstance(image, Image.Image):
        pil_img = image
    elif isinstance(image, np.ndarray):
        arr = image
        if arr.ndim == 3 and arr.shape[2] == 1:
            arr = arr[:, :, 0]
        if np.issubdtype(arr.dtype, np.floating):
            if arr.size > 0 and arr.max() <= 1.0 and arr.min() >= 0.0:
                arr = (arr * 255.0).round().clip(0, 255).astype(np.uint8)
            else:
                arr = arr.clip(0, 255).astype(np.uint8)
        else:
            arr = arr.astype(np.uint8)
        pil_img = Image.fromarray(arr)
    else:
        raise TypeError(f"Unsupported image type: {type(image)}")

    gray = pil_img.convert("L").resize((28, 28), Image.Resampling.BILINEAR)
    normalized = np.asarray(gray, dtype=np.float32) / 255.0
    return torch.from_numpy(normalized).unsqueeze(0)

