"""Train the lightweight 3-block SketchCNN on Quick, Draw! Cat vs Dog splits."""

from __future__ import annotations

import argparse
import copy
import json
import random
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import SketchCNN

SEED = 42
BATCH_SIZE = 64
EPOCHS = 15
LR = 1e-3
PATIENCE = 4

SPLITS_PATH = ROOT_DIR / "data" / "processed" / "splits.npz"
MODEL_OUT = ROOT_DIR / "models" / "best_model.pt"
CURVES_OUT = ROOT_DIR / "reports" / "figures" / "training_curves.png"
HISTORY_OUT = ROOT_DIR / "reports" / "training_history.json"


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_train_val_loaders(
    splits_path: Path, fast_dev_run: bool = False
) -> tuple[DataLoader, DataLoader]:
    """Load ONLY X_train, y_train, X_val, y_val and return Windows-safe DataLoaders."""
    with np.load(splits_path) as data:
        X_train = data["X_train"]
        y_train = data["y_train"]
        X_val = data["X_val"]
        y_val = data["y_val"]

    if fast_dev_run:
        X_train, y_train = X_train[:100], y_train[:100]
        X_val, y_val = X_val[:50], y_val[:50]

    X_train_t = torch.from_numpy(X_train.astype(np.float32) / 255.0).unsqueeze(1)
    y_train_t = torch.from_numpy(y_train.astype(np.float32)).unsqueeze(1)
    X_val_t = torch.from_numpy(X_val.astype(np.float32) / 255.0).unsqueeze(1)
    y_val_t = torch.from_numpy(y_val.astype(np.float32)).unsqueeze(1)

    train_loader = DataLoader(
        TensorDataset(X_train_t, y_train_t),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
    )
    val_loader = DataLoader(
        TensorDataset(X_val_t, y_val_t),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )
    return train_loader, val_loader


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None = None,
) -> tuple[float, float]:
    """Run one train or eval epoch and return (avg_loss, accuracy)."""
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    correct = 0
    total = 0

    ctx = torch.enable_grad() if is_train else torch.no_grad()
    with ctx:
        for inputs, targets in loader:
            inputs = inputs.to(device)
            targets = targets.to(device)

            if is_train:
                optimizer.zero_grad()

            logits = model(inputs)
            loss = criterion(logits, targets)

            if is_train:
                loss.backward()
                optimizer.step()

            batch_size = inputs.size(0)
            total_loss += float(loss.item()) * batch_size
            preds = (torch.sigmoid(logits) >= 0.5).float()
            correct += int((preds == targets).sum().item())
            total += batch_size

    return float(total_loss / total), float(correct / total)


def save_training_curves(history: dict[str, list[float]], out_path: Path) -> None:
    """Plot and save train/val loss and accuracy curves."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

    ax1.plot(epochs, history["train_loss"], label="Train Loss", marker="o")
    ax1.plot(epochs, history["val_loss"], label="Val Loss", marker="s")
    ax1.set_title("Loss Curves")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE Loss")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(epochs, history["train_acc"], label="Train Acc", marker="o")
    ax2.plot(epochs, history["val_acc"], label="Val Acc", marker="s")
    ax2.set_title("Accuracy Curves")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def train(fast_dev_run: bool = False) -> None:
    set_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_loader, val_loader = load_train_val_loaders(SPLITS_PATH, fast_dev_run=fast_dev_run)

    model = SketchCNN().to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"Total parameters: {total_params:,}")

    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    max_epochs = 1 if fast_dev_run else EPOCHS
    best_val_loss = float("inf")
    best_val_acc = 0.0
    best_epoch = 0
    best_weights = copy.deepcopy(model.state_dict())
    epochs_no_improve = 0

    history: dict[str, list[float]] = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(1, max_epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, device, optimizer)
        val_loss, val_acc = run_epoch(model, val_loader, criterion, device, optimizer=None)

        history["train_loss"].append(float(train_loss))
        history["train_acc"].append(float(train_acc))
        history["val_loss"].append(float(val_loss))
        history["val_acc"].append(float(val_acc))

        print(
            f"Epoch {epoch:02d}/{max_epochs:02d} | "
            f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
            f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = float(val_loss)
            best_val_acc = float(val_acc)
            best_epoch = epoch
            best_weights = copy.deepcopy(model.state_dict())
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1
            if not fast_dev_run and epochs_no_improve >= PATIENCE:
                print(f"Early stopping triggered at epoch {epoch} (patience={PATIENCE}).")
                break

    if fast_dev_run:
        print("Fast dev run completed successfully (skipped saving model and plots).")
        return

    MODEL_OUT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_weights, MODEL_OUT)
    save_training_curves(history, CURVES_OUT)

    HISTORY_OUT.parent.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_OUT, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2)

    size_kb = MODEL_OUT.stat().st_size / 1024.0
    print(f"Saved best model (epoch {best_epoch}) to {MODEL_OUT} ({size_kb:.1f} KB / {size_kb / 1024:.3f} MB)")
    print(f"Best Val Loss: {best_val_loss:.4f} | Best Val Acc: {best_val_acc:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train SketchCNN on Quick, Draw! dataset.")
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Run 1 epoch on 100 train / 50 val samples without saving artifacts.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    train(fast_dev_run=args.fast_dev_run)

