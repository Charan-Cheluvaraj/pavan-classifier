"""Lightweight 3-block Custom CNN for 28x28 grayscale sketch classification."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import torch
import torch.nn as nn


class SketchCNN(nn.Module):
    """3-block CNN mapping (B, 1, 28, 28) grayscale sketches to binary logits (B, 1)."""

    def __init__(self) -> None:
        super().__init__()
        self.features = nn.Sequential(
            # Block 1
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 2
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            # Block 3
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def load_model(weights_path: Union[str, Path], device: Union[str, torch.device] = "cpu") -> SketchCNN:
    """Instantiate SketchCNN, load state_dict safely with weights_only=True, and set eval mode."""
    model = SketchCNN()
    state_dict = torch.load(weights_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model

