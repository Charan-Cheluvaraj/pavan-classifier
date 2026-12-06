"""Evaluate SketchCNN on the unseen Quick, Draw! test set and optional hand-drawn OOD sketches."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import load_model
from src.preprocessing import preprocess_image

CLASS_NAMES = ["Cat", "Dog"]
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
BATCH_SIZE = 64

SPLITS_PATH = ROOT_DIR / "data" / "processed" / "splits.npz"
MODEL_PATH = ROOT_DIR / "models" / "best_model.pt"
OOD_DIR = ROOT_DIR / "data" / "ood_test"
FIGURES_DIR = ROOT_DIR / "reports" / "figures"
RESULTS_OUT = ROOT_DIR / "reports" / "evaluation_results.json"


def evaluate_in_domain(
    model: torch.nn.Module,
    splits_path: Path,
    fast_dev_run: bool = False,
) -> tuple[dict[str, float | int], np.ndarray, np.ndarray, np.ndarray]:
    """Evaluate model on X_test, y_test from splits.npz on CPU."""
    with np.load(splits_path) as data:
        X_test = data["X_test"]
        y_test = data["y_test"]

    if fast_dev_run:
        X_test = X_test[:100]
        y_test = y_test[:100]

    X_test_t = torch.from_numpy(X_test.astype(np.float32) / 255.0).unsqueeze(1)
    y_test_arr = y_test.astype(np.int64)

    loader = DataLoader(
        TensorDataset(X_test_t),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
    )

    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for (batch_x,) in loader:
            logits = model(batch_x)
            probs = torch.sigmoid(logits).squeeze(1).cpu().numpy()
            probs_list.append(probs)

    y_prob = np.concatenate(probs_list, axis=0)
    y_pred = (y_prob >= 0.5).astype(np.int64)

    metrics: dict[str, float | int] = {
        "num_samples": int(len(y_test_arr)),
        "accuracy": float(accuracy_score(y_test_arr, y_pred)),
        "precision": float(precision_score(y_test_arr, y_pred, zero_division=0)),
        "recall": float(recall_score(y_test_arr, y_pred, zero_division=0)),
        "f1": float(f1_score(y_test_arr, y_pred, zero_division=0)),
        "roc_auc": float(roc_auc_score(y_test_arr, y_prob)),
    }
    return metrics, y_test_arr, y_pred, y_prob


def save_in_domain_plots(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    figures_dir: Path,
) -> None:
    """Save confusion_matrix.png and roc_curve.png."""
    figures_dir.mkdir(parents=True, exist_ok=True)

    fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_true, y_pred, display_labels=CLASS_NAMES, cmap="Blues", ax=ax_cm
    )
    ax_cm.set_title("Quick, Draw! Test Confusion Matrix")
    plt.tight_layout()
    fig_cm.savefig(figures_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig_cm)

    fig_roc, ax_roc = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_true, y_prob, name="SketchCNN", ax=ax_roc)
    ax_roc.set_title("Quick, Draw! Test ROC Curve")
    ax_roc.grid(True, alpha=0.3)
    plt.tight_layout()
    fig_roc.savefig(figures_dir / "roc_curve.png", dpi=150)
    plt.close(fig_roc)


def collect_ood_files(ood_dir: Path) -> list[tuple[Path, int]]:
    """Collect (path, true_label) pairs from ood_dir/cat and ood_dir/dog."""
    samples: list[tuple[Path, int]] = []
    for label_idx, folder_name in enumerate(["cat", "dog"]):
        sub_dir = ood_dir / folder_name
        if not sub_dir.exists():
            continue
        files = sorted(
            p for p in sub_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS
        )
        for p in files:
            samples.append((p, label_idx))
    return samples


def evaluate_ood(
    model: torch.nn.Module,
    ood_dir: Path,
    figures_dir: Path,
    save_artifacts: bool = True,
) -> dict[str, Any]:
    """Evaluate model on hand-drawn OOD sketches if present."""
    samples = collect_ood_files(ood_dir)
    if not samples:
        print(
            f"OOD evaluation skipped: no images found in {ood_dir / 'cat'} or {ood_dir / 'dog'}."
        )
        return {
            "skipped": True,
            "reason": "No images found in data/ood_test/cat/ or data/ood_test/dog/",
        }

    predictions: list[dict[str, Any]] = []
    visual_items: list[tuple[Image.Image, np.ndarray, dict[str, Any]]] = []

    with torch.no_grad():
        for img_path, true_idx in samples:
            with Image.open(img_path) as raw_pil:
                orig_rgb = raw_pil.convert("RGB")
                tensor = preprocess_image(orig_rgb)
                logit = model(tensor.unsqueeze(0))
                prob_dog = float(torch.sigmoid(logit).item())

            pred_idx = 1 if prob_dog >= 0.5 else 0
            confidence = prob_dog if pred_idx == 1 else 1.0 - prob_dog

            record = {
                "filename": f"{CLASS_NAMES[true_idx].lower()}/{img_path.name}",
                "true_label": CLASS_NAMES[true_idx],
                "predicted_label": CLASS_NAMES[pred_idx],
                "confidence": float(confidence),
                "correct": bool(pred_idx == true_idx),
            }
            predictions.append(record)
            visual_items.append((orig_rgb, tensor.squeeze(0).numpy(), record))

    ood_accuracy = float(sum(1 for r in predictions if r["correct"]) / len(predictions))

    if save_artifacts:
        save_domain_shift_comparison(visual_items, figures_dir / "domain_shift_comparison.png")

    return {
        "skipped": False,
        "num_samples": int(len(predictions)),
        "accuracy": ood_accuracy,
        "predictions": predictions,
    }


def save_domain_shift_comparison(
    visual_items: list[tuple[Image.Image, np.ndarray, dict[str, Any]]],
    out_path: Path,
) -> None:
    """Save side-by-side original vs 28x28 preprocessed OOD comparison grid (up to 8 images)."""
    cats = [item for item in visual_items if item[2]["true_label"] == "Cat"]
    dogs = [item for item in visual_items if item[2]["true_label"] == "Dog"]

    selected: list[tuple[Image.Image, np.ndarray, dict[str, Any]]] = []
    for c_item, d_item in zip(cats, dogs):
        if len(selected) < 8:
            selected.append(c_item)
        if len(selected) < 8:
            selected.append(d_item)
    for item in cats[len(dogs) :] + dogs[len(cats) :]:
        if len(selected) >= 8:
            break
        selected.append(item)

    n = len(selected)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(n, 2, figsize=(7, 2.6 * n))
    if n == 1:
        axes = np.expand_dims(axes, axis=0)

    for row, (orig_rgb, proc_28, rec) in enumerate(selected):
        ax_orig, ax_proc = axes[row, 0], axes[row, 1]

        ax_orig.imshow(orig_rgb)
        ax_orig.set_title(f"Original: {rec['filename']}", fontsize=9)
        ax_orig.axis("off")

        ax_proc.imshow(proc_28, cmap="gray", vmin=0.0, vmax=1.0)
        status = "OK" if rec["correct"] else "WRONG"
        ax_proc.set_title(
            f"28x28 Seen | True: {rec['true_label']} | "
            f"Pred: {rec['predicted_label']} ({rec['confidence']:.1%}) [{status}]",
            fontsize=9,
        )
        ax_proc.axis("off")

    plt.suptitle("Domain Shift Comparison: Hand-Drawn OOD vs 28x28 CNN Input", fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def evaluate(
    fast_dev_run: bool = False,
    model_path: Path = MODEL_PATH,
    splits_path: Path = SPLITS_PATH,
    ood_dir: Path = OOD_DIR,
    figures_dir: Path = FIGURES_DIR,
    results_out: Path = RESULTS_OUT,
) -> dict[str, Any]:
    """Run in-domain and OOD evaluation on CPU and optionally write report artifacts."""
    device = torch.device("cpu")
    model = load_model(model_path, device=device)

    in_domain_metrics, y_true, y_pred, y_prob = evaluate_in_domain(
        model, splits_path, fast_dev_run=fast_dev_run
    )

    print("In-Domain Test Metrics (CPU):")
    print(
        f"  Samples:   {in_domain_metrics['num_samples']}\n"
        f"  Accuracy:  {in_domain_metrics['accuracy']:.4f}\n"
        f"  Precision: {in_domain_metrics['precision']:.4f}\n"
        f"  Recall:    {in_domain_metrics['recall']:.4f}\n"
        f"  F1-score:  {in_domain_metrics['f1']:.4f}\n"
        f"  ROC-AUC:   {in_domain_metrics['roc_auc']:.4f}"
    )

    ood_results = evaluate_ood(
        model, ood_dir, figures_dir, save_artifacts=not fast_dev_run
    )
    if not ood_results["skipped"]:
        print(f"OOD Accuracy ({ood_results['num_samples']} samples): {ood_results['accuracy']:.4f}")
        for rec in ood_results["predictions"]:
            print(
                f"  {rec['filename']}: True={rec['true_label']} "
                f"Pred={rec['predicted_label']} ({rec['confidence']:.4f})"
            )

    results = {
        "in_domain": in_domain_metrics,
        "ood": ood_results,
    }

    if fast_dev_run:
        print("Fast dev run completed successfully (skipped saving evaluation reports/plots).")
        return results

    save_in_domain_plots(y_true, y_pred, y_prob, figures_dir)
    results_out.parent.mkdir(parents=True, exist_ok=True)
    with open(results_out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved evaluation results to {results_out}")
    return results


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate SketchCNN on test and OOD data.")
    parser.add_argument(
        "--fast-dev-run",
        action="store_true",
        help="Evaluate on 100 test samples without overwriting report files.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    evaluate(fast_dev_run=args.fast_dev_run)

