"""Tests for model evaluation script and metrics."""

import subprocess
import sys
from pathlib import Path

from src.evaluate import evaluate

ROOT_DIR = Path(__file__).resolve().parent.parent


def test_evaluate_fast_dev_run_metrics() -> None:
    results = evaluate(fast_dev_run=True)
    assert "in_domain" in results
    metrics = results["in_domain"]
    assert metrics["num_samples"] == 100

    for key in ("accuracy", "precision", "recall", "f1", "roc_auc"):
        assert key in metrics, f"Missing metric {key}"
        val = metrics[key]
        assert isinstance(val, float), f"{key} must be float, got {type(val)}"
        assert 0.0 <= val <= 1.0, f"{key}={val} out of [0.0, 1.0]"


def test_evaluate_cli_fast_dev_run() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT_DIR / "src" / "evaluate.py"), "--fast-dev-run"],
        cwd=str(ROOT_DIR),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"CLI failed:\n{proc.stderr}\n{proc.stdout}"

