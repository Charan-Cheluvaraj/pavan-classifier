"""CPU-safe inference module for the Cat vs Dog SketchCNN."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from PIL import Image

from src.preprocessing import ImageInput, preprocess_image


def predict_sketch(
    image: ImageInput,
    model: torch.nn.Module,
    device: str | torch.device = "cpu",
) -> dict[str, Any]:
    """Preprocess an input sketch and return class scores, prediction, confidence, and 28x28 preview."""
    tensor = preprocess_image(image)  # (1, 28, 28) float32 in [0.0, 1.0]

    with torch.no_grad():
        logit = model(tensor.unsqueeze(0).to(device))
        p_dog = float(torch.sigmoid(logit).item())

    p_cat = float(1.0 - p_dog)
    predicted_label = "Dog" if p_dog >= 0.5 else "Cat"
    confidence = float(max(p_dog, p_cat))

    arr_28 = (tensor.squeeze(0).cpu().numpy() * 255.0).round().clip(0, 255).astype(np.uint8)
    preview_image = Image.fromarray(arr_28, mode="L").resize(
        (140, 140), Image.Resampling.NEAREST
    )

    return {
        "scores": {"Cat": p_cat, "Dog": p_dog},
        "predicted_label": predicted_label,
        "confidence": confidence,
        "preview_image": preview_image,
    }

