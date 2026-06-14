"""
AI-Powered Fashion Design Assistant — Gradio interface.

A multi-tab UI wired to the project's generation and retrieval pipelines:

  * Sketch2Design — upload a hand-drawn sketch, get a rendered garment.
  * StyleMixer    — blend two style reference images into a new design.
  * WardrobeGen   — occasion + body type + preferences -> outfit recommendations
                    via the CLIP/ChromaDB RAG index.

Models are loaded lazily on first use within each tab. Run:

    python -m app.gradio_app                 # local
    python -m app.gradio_app --share         # public link
"""

from __future__ import annotations

import argparse

import gradio as gr

from app.services import (
    BODY_TYPE_ADVICE,
    DEFAULT_CHROMA,
    sketch2design_handler,
    stylemixer_handler,
    wardrobegen_handler,
)
from pipelines.inference.fashion_prompts import list_categories

CATEGORIES = list_categories()
BODY_TYPES = list(BODY_TYPE_ADVICE.keys())


# --------------------------------------------------------------------------- #
# Tab builders
# --------------------------------------------------------------------------- #
def _sketch_tab() -> None:
    gr.Markdown("### Sketch2Design\nUpload a hand-drawn garment sketch and render a realistic design.")
    with gr.Row():
        with gr.Column(scale=1):
            sketch = gr.Image(label="Hand-drawn sketch", type="pil", height=320)
            category = gr.Dropdown(CATEGORIES, value="dress", label="Garment category")
            color = gr.Textbox(label="Color", placeholder="e.g. emerald green")
            fabric = gr.Textbox(label="Fabric", placeholder="e.g. silk satin")
            style_modifier = gr.Textbox(label="Style modifier", placeholder="e.g. haute couture")
            with gr.Accordion("Advanced", open=False):
                steps = gr.Slider(10, 60, value=35, step=1, label="Steps")
                guidance = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale")
                sketch_scale = gr.Slider(0.1, 1.5, value=0.8, step=0.05,
                                         label="Sketch conditioning strength")
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
            run = gr.Button("Generate design", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(label="Generated design", height=420)
            out_ctrl = gr.Image(label="Control map (preprocessed sketch)", height=200)
            out_prompt = gr.Textbox(label="Prompt / status", lines=3)

    run.click(
        sketch2design_handler,
        inputs=[sketch, category, color, fabric, style_modifier,
                steps, guidance, sketch_scale, seed],
        outputs=[out_img, out_ctrl, out_prompt],
    )


def _stylemixer_tab() -> None:
    gr.Markdown("### StyleMixer\nBlend two style references into a single cohesive design.")
    with gr.Row():
        with gr.Column(scale=1):
            with gr.Row():
                ref_a = gr.Image(label="Style reference A", type="pil", height=240)
                ref_b = gr.Image(label="Style reference B", type="pil", height=240)
            blend = gr.Slider(0.0, 1.0, value=0.5, step=0.05,
                              label="Blend (0 = A · 1 = B)")
            category = gr.Dropdown(CATEGORIES, value="dress", label="Target garment")
            garment = gr.Textbox(label="Garment override", placeholder="optional, e.g. wrap dress")
            fabric = gr.Textbox(label="Fabric", placeholder="optional, e.g. crepe")
            with gr.Accordion("Advanced", open=False):
                steps = gr.Slider(10, 60, value=30, step=1, label="Steps")
                guidance = gr.Slider(1.0, 15.0, value=7.5, step=0.5, label="Guidance scale")
                seed = gr.Number(value=-1, label="Seed (-1 = random)", precision=0)
            run = gr.Button("Mix styles", variant="primary")
        with gr.Column(scale=1):
            out_img = gr.Image(label="Mixed design", height=420)
            out_info = gr.Markdown()

    run.click(
        stylemixer_handler,
        inputs=[ref_a, ref_b, blend, category, garment, fabric, steps, guidance, seed],
        outputs=[out_img, out_info],
    )


def _wardrobe_tab() -> None:
    gr.Markdown(
        "### WardrobeGen\nDescribe the occasion, body type, and preferences to get "
        "outfit recommendations retrieved from the style index."
    )
    with gr.Row():
        with gr.Column(scale=1):
            occasion = gr.Textbox(label="Occasion", placeholder="e.g. summer wedding guest")
            body_type = gr.Dropdown(BODY_TYPES, value=BODY_TYPES[0], label="Body type")
            preferences = gr.Textbox(
                label="Preferences", lines=2,
                placeholder="e.g. pastel colors, sustainable fabrics, no sleeveless",
            )
            category = gr.Dropdown(["any", *CATEGORIES], value="any", label="Category filter")
            k = gr.Slider(1, 10, value=5, step=1, label="Number of recommendations")
            with gr.Accordion("Advanced", open=False):
                persist_dir = gr.Textbox(value=DEFAULT_CHROMA, label="Chroma index path")
            run = gr.Button("Recommend outfits", variant="primary")
        with gr.Column(scale=1):
            gallery = gr.Gallery(label="Recommended styles", columns=3, height=360)
            advice = gr.Markdown()

    run.click(
        wardrobegen_handler,
        inputs=[occasion, body_type, preferences, category, k, persist_dir],
        outputs=[gallery, advice],
    )


# --------------------------------------------------------------------------- #
# App
# --------------------------------------------------------------------------- #
def build_app() -> "gr.Blocks":
    with gr.Blocks(title="AI Fashion Design Assistant", theme=gr.themes.Soft()) as demo:
        gr.Markdown("# 👗 AI-Powered Fashion Design Assistant")
        with gr.Tabs():
            with gr.Tab("Sketch2Design"):
                _sketch_tab()
            with gr.Tab("StyleMixer"):
                _stylemixer_tab()
            with gr.Tab("WardrobeGen"):
                _wardrobe_tab()
        gr.Markdown(
            "_Models load on first run in each tab; the initial generation may take a while._"
        )
    return demo


def main(argv: list[str] | None = None) -> int:
    import logging

    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    p = argparse.ArgumentParser(description="Launch the Fashion Design Assistant UI.")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="Create a public Gradio link.")
    args = p.parse_args(argv)

    build_app().launch(server_name=args.host, server_port=args.port, share=args.share)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
