"""Gradio 6.x web demo for the Hand-Drawn Cat vs Dog Sketch Classifier."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import gradio as gr
from PIL import Image

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.model import load_model
from src.predict import predict_sketch

MODEL_PATH = ROOT_DIR / "models" / "best_model.pt"
DEMO_DIR = ROOT_DIR / "demo_samples"

MODEL = load_model(MODEL_PATH, device="cpu")
EXAMPLE_PATHS = sorted(str(p) for p in DEMO_DIR.glob("*.png"))


def classify_sketch(image: Image.Image | None) -> tuple[dict[str, float], Image.Image | None, str]:
    """Run CPU inference for Gradio UI and format prediction + status markdown."""
    if image is None:
        return {}, None, "Upload a sketch or click one of the demo examples below."

    result = predict_sketch(image, MODEL, device="cpu")
    label = result["predicted_label"]
    conf = result["confidence"]

    if conf < 0.65:
        status = (
            f"**Status:** Low confidence (**{conf:.1%}** for **{label}**). "
            "Real hand-drawn paper photos or inverted backgrounds (dark strokes on white paper) "
            "often cause domain-shift errors because the CNN was trained on 28x28 white-on-black Quick, Draw! bitmaps."
        )
    else:
        status = f"**Status:** Predicted **{label}** with **{conf:.1%}** confidence."

    return result["scores"], result["preview_image"], status


def build_demo() -> gr.Blocks:
    """Build the Gradio Blocks interface."""
    with gr.Blocks() as demo:
        gr.Markdown(
            "# Hand-Drawn Cat vs Dog Sketch Classifier\n"
            "Trained on 28x28 white-on-black Quick, Draw! bitmaps (3-block Custom CNN, CPU-ready). "
            "Real hand-drawn paper sketches may fail due to domain shift, background polarity mismatch, and 28x28 resolution loss."
        )

        with gr.Row():
            with gr.Column():
                image_input = gr.Image(
                    type="pil",
                    label="Upload Sketch (Dataset Sample or Hand-Drawn)",
                )
                classify_btn = gr.Button("Classify Sketch", variant="primary")
            with gr.Column():
                label_output = gr.Label(
                    num_top_classes=2,
                    label="Prediction & Confidence",
                )
                preview_output = gr.Image(
                    type="pil",
                    label="What the CNN Actually Sees (28x28 Preprocessed)",
                )
                status_output = gr.Markdown(
                    value="Upload a sketch or click one of the demo examples below."
                )

        if EXAMPLE_PATHS:
            gr.Examples(
                examples=[[path] for path in EXAMPLE_PATHS],
                inputs=[image_input],
                outputs=[label_output, preview_output, status_output],
                fn=classify_sketch,
                cache_examples=False,
                label="Quick, Draw! Test Examples (Click to Load & Classify)",
            )

        classify_btn.click(
            fn=classify_sketch,
            inputs=[image_input],
            outputs=[label_output, preview_output, status_output],
        )
        image_input.change(
            fn=classify_sketch,
            inputs=[image_input],
            outputs=[label_output, preview_output, status_output],
        )

    return demo


demo = build_demo()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Launch the Cat vs Dog Sketch Classifier Gradio app.")
    parser.add_argument("--share", action="store_true", help="Create a public Gradio share link (useful on Colab).")
    parser.add_argument("--port", type=int, default=7860, help="Server port (default: 7860).")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    demo.launch(server_port=args.port, share=args.share, theme=gr.themes.Soft())

