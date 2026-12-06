"""Tests for CPU inference helper and Gradio app construction."""

from pathlib import Path

import gradio as gr
from PIL import Image

from src.model import load_model
from src.predict import predict_sketch

ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / "models" / "best_model.pt"
DEMO_DIR = ROOT_DIR / "demo_samples"


def test_predict_sketch_on_demo_samples() -> None:
    model = load_model(MODEL_PATH, device="cpu")

    for fname in ("cat_01.png", "dog_01.png"):
        sample_path = DEMO_DIR / fname
        assert sample_path.exists(), f"Missing demo sample {sample_path}"

        result = predict_sketch(sample_path, model, device="cpu")
        scores = result["scores"]

        assert set(scores.keys()) == {"Cat", "Dog"}
        total_prob = scores["Cat"] + scores["Dog"]
        assert abs(total_prob - 1.0) < 1e-5, f"Probabilities did not sum to 1.0: {total_prob}"
        assert result["predicted_label"] in {"Cat", "Dog"}
        assert 0.5 <= result["confidence"] <= 1.0
        assert isinstance(result["preview_image"], Image.Image)
        assert result["preview_image"].size == (140, 140)


def test_gradio_app_builds_without_launch() -> None:
    import app.gradio_app as gradio_app

    assert isinstance(gradio_app.demo, gr.Blocks)
    scores, preview, status = gradio_app.classify_sketch(None)
    assert scores == {}
    assert preview is None
    assert isinstance(status, str)

