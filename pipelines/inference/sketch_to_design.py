"""
Sketch-to-fashion-design workflow.

Takes a hand-drawn garment sketch and renders a realistic design that follows
the sketch's outline, optionally also constrained by a body pose and/or depth
reference. The text prompt is built from the fashion prompt-template library so
the output respects garment family, fabric, color, and styling.

Pipeline
--------
    sketch image ──► sketch ControlNet (scribble/lineart)  ┐
    pose ref     ──► pose  ControlNet (optional)           ├─► SDXL ──► design
    depth ref    ──► depth ControlNet (optional)           ┘
    category + slots ──► fashion prompt + negative prompt

Usage
-----
    from pipelines.inference.sketch_to_design import sketch_to_design

    result = sketch_to_design(
        sketch="sketches/evening_gown.png",
        category="dress",
        color="emerald green",
        fabric="silk satin",
        seed=42,
    )
    result.save("data/processed/outputs", prefix="design")

CLI
---
    python -m pipelines.inference.sketch_to_design \
        --sketch sketches/gown.png --category dress \
        --color "emerald green" --fabric "silk satin" \
        --sketch-scale 0.8 --steps 35 --seed 42 \
        --out data/processed/outputs --save-control
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

from pipelines.inference.controlnet_generator import ControlInput, ControlNetGenerator
from pipelines.inference.fashion_prompts import build_prompt, list_categories
from pipelines.inference.sdxl_generator import GenerationConfig, GenerationResult

log = logging.getLogger("sketch2design")

# Slot names the workflow forwards to the fashion prompt builder.
PROMPT_SLOTS = ("garment", "fabric", "color", "style", "setting")


def sketch_to_design(
    sketch: str | Path,
    category: str = "dress",
    *,
    # generation params
    steps: int = 35,
    guidance_scale: float = 7.5,
    seed: int | None = None,
    num_images: int = 1,
    width: int = 1024,
    height: int = 1024,
    # sketch control params
    sketch_scale: float = 0.8,
    sketch_guidance_end: float = 1.0,
    invert_sketch: bool = True,
    preprocess_sketch: bool = True,
    # optional extra controls
    pose_ref: str | Path | None = None,
    pose_scale: float = 0.7,
    depth_ref: str | Path | None = None,
    depth_scale: float = 0.6,
    # prompt overrides
    style_modifier: str | None = None,
    extra_negative: str | None = None,
    # shared generator (reuse across calls to avoid reloading models)
    generator: ControlNetGenerator | None = None,
    return_control_maps: bool = False,
    **slots: str,
) -> GenerationResult:
    """
    Render a realistic garment design from a hand-drawn sketch.

    Parameters mirror the fashion template slots (garment/fabric/color/style/
    setting) plus ControlNet strengths. `pose_ref`/`depth_ref` add multi-control
    conditioning when supplied.
    """
    prompt, negative = build_prompt(
        category,
        style_modifier=style_modifier,
        **{k: v for k, v in slots.items() if k in PROMPT_SLOTS and v},
    )
    if extra_negative:
        negative = f"{negative}, {extra_negative}"

    config = GenerationConfig(
        prompt=prompt,
        negative_prompt=negative,
        num_inference_steps=steps,
        guidance_scale=guidance_scale,
        seed=seed,
        num_images=num_images,
        width=width,
        height=height,
    )

    controls = [
        ControlInput(
            control_type="sketch",
            image=sketch,
            conditioning_scale=sketch_scale,
            guidance_end=sketch_guidance_end,
            invert_sketch=invert_sketch,
            preprocess=preprocess_sketch,
        )
    ]
    if pose_ref is not None:
        controls.append(
            ControlInput("pose", pose_ref, conditioning_scale=pose_scale)
        )
    if depth_ref is not None:
        controls.append(
            ControlInput("depth", depth_ref, conditioning_scale=depth_scale)
        )

    gen = generator or ControlNetGenerator()
    log.info("Sketch-to-design [%s]: %s", category, prompt)
    return gen.generate(config, controls, return_control_maps=return_control_maps)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_cli() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Render a realistic fashion design from a hand-drawn sketch."
    )
    p.add_argument("--sketch", required=True, type=Path, help="Hand-drawn sketch image.")
    p.add_argument("--category", default="dress",
                   help=f"Fashion category. One of: {', '.join(list_categories())}")
    # prompt slots
    for slot in PROMPT_SLOTS:
        p.add_argument(f"--{slot}", default=None)
    p.add_argument("--style-modifier", default=None)
    p.add_argument("--extra-negative", default=None)
    # generation
    p.add_argument("--steps", type=int, default=35)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num", type=int, default=1)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    # sketch control
    p.add_argument("--sketch-scale", type=float, default=0.8)
    p.add_argument("--sketch-guidance-end", type=float, default=1.0)
    p.add_argument("--no-invert-sketch", action="store_true",
                   help="Do not invert the sketch (use if lines are already light-on-dark).")
    p.add_argument("--no-preprocess-sketch", action="store_true",
                   help="Feed the sketch directly as the control map.")
    # extra controls
    p.add_argument("--pose-ref", type=Path, default=None)
    p.add_argument("--pose-scale", type=float, default=0.7)
    p.add_argument("--depth-ref", type=Path, default=None)
    p.add_argument("--depth-scale", type=float, default=0.6)
    # backend
    p.add_argument("--device", default=None)
    p.add_argument("--cpu-offload", action="store_true")
    # output
    p.add_argument("--out", type=Path, default=Path("data/processed/outputs"))
    p.add_argument("--prefix", default="design")
    p.add_argument("--save-control", action="store_true",
                   help="Also save the preprocessed control map(s).")
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    args = _build_cli().parse_args(argv)

    gen = ControlNetGenerator(device=args.device, enable_cpu_offload=args.cpu_offload)
    slots = {k: getattr(args, k) for k in PROMPT_SLOTS if getattr(args, k)}

    result = sketch_to_design(
        sketch=args.sketch,
        category=args.category,
        steps=args.steps,
        guidance_scale=args.guidance,
        seed=args.seed,
        num_images=args.num,
        width=args.width,
        height=args.height,
        sketch_scale=args.sketch_scale,
        sketch_guidance_end=args.sketch_guidance_end,
        invert_sketch=not args.no_invert_sketch,
        preprocess_sketch=not args.no_preprocess_sketch,
        pose_ref=args.pose_ref,
        pose_scale=args.pose_scale,
        depth_ref=args.depth_ref,
        depth_scale=args.depth_scale,
        style_modifier=args.style_modifier,
        extra_negative=args.extra_negative,
        generator=gen,
        return_control_maps=args.save_control,
        **slots,
    )

    paths = result.save(args.out, prefix=args.prefix)

    if args.save_control:
        maps = result.metadata.get("_control_maps", [])
        for i, cmap in enumerate(maps):
            cpath = args.out / f"{args.prefix}_control_{i}.png"
            cmap.save(cpath)
            log.info("Saved control map -> %s", cpath)

    log.info("Done: %s", ", ".join(str(p) for p in paths))
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
