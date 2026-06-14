"""
Stable Diffusion XL text-to-image generation pipeline (diffusers).

Provides a reusable `SDXLGenerator` class with a `GenerationConfig` for fully
configurable prompt / negative prompt / steps / guidance scale / size / seed,
plus first-class integration with the fashion prompt-template library.

Heavy dependencies (torch, diffusers, PIL) are imported lazily so this module
can be imported, introspected, and unit-tested on machines without a GPU or
the diffusers stack installed.

Example
-------
    from pipelines.inference.sdxl_generator import SDXLGenerator, GenerationConfig

    gen = SDXLGenerator()              # loads SDXL base on first generate()
    result = gen.generate(GenerationConfig(
        prompt="a flowing emerald silk evening gown, studio lighting",
        negative_prompt="blurry, deformed",
        num_inference_steps=35,
        guidance_scale=7.5,
        seed=42,
    ))
    result.save("data/processed/outputs", prefix="gown")

    # Or straight from the fashion template library:
    result = gen.generate_from_template(
        "ethnic", color="royal blue", fabric="banarasi silk", seed=7,
    )
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pipelines.inference.fashion_prompts import build_prompt

if TYPE_CHECKING:  # only for type checkers; never imported at runtime here
    from PIL.Image import Image

log = logging.getLogger("sdxl")

SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_REFINER = "stabilityai/stable-diffusion-xl-refiner-1.0"


# --------------------------------------------------------------------------- #
# Config
# --------------------------------------------------------------------------- #
@dataclass
class GenerationConfig:
    """All knobs for a single generation request."""

    prompt: str
    negative_prompt: str = ""
    num_inference_steps: int = 30
    guidance_scale: float = 7.5
    width: int = 1024
    height: int = 1024
    num_images: int = 1
    seed: int | None = None
    # Fraction of steps handed to the refiner (0 disables it).
    refiner_strength: float = 0.0

    def __post_init__(self) -> None:
        if not self.prompt or not self.prompt.strip():
            raise ValueError("`prompt` must be a non-empty string.")
        if self.num_inference_steps < 1:
            raise ValueError("`num_inference_steps` must be >= 1.")
        if self.guidance_scale < 0:
            raise ValueError("`guidance_scale` must be >= 0.")
        if self.num_images < 1:
            raise ValueError("`num_images` must be >= 1.")
        # SDXL is trained on multiples of 8 (typically 1024-area buckets).
        for dim_name, dim in (("width", self.width), ("height", self.height)):
            if dim % 8 != 0:
                raise ValueError(f"`{dim_name}` ({dim}) must be a multiple of 8.")


@dataclass
class GenerationResult:
    """Generated images plus the metadata needed to reproduce them."""

    images: list["Image"]
    config: GenerationConfig
    seeds: list[int]
    model_id: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def save(
        self,
        out_dir: str | Path,
        prefix: str = "sdxl",
        save_sidecar: bool = True,
    ) -> list[Path]:
        """
        Save images as PNGs to *out_dir*, returning the written paths.

        When `save_sidecar` is True, a single JSON file records prompts, seeds,
        and settings so any image can be regenerated.
        """
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths: list[Path] = []
        for i, (img, seed) in enumerate(zip(self.images, self.seeds)):
            path = out / f"{prefix}_{seed}_{i}.png"
            img.save(path)
            paths.append(path)

        if save_sidecar:
            import json

            sidecar = out / f"{prefix}_metadata.json"
            payload = {
                "model_id": self.model_id,
                "prompt": self.config.prompt,
                "negative_prompt": self.config.negative_prompt,
                "num_inference_steps": self.config.num_inference_steps,
                "guidance_scale": self.config.guidance_scale,
                "width": self.config.width,
                "height": self.config.height,
                "seeds": self.seeds,
                "files": [p.name for p in paths],
                **self.metadata,
            }
            sidecar.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        log.info("Saved %d image(s) to %s", len(paths), out)
        return paths


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class SDXLGenerator:
    """
    Lazy-loading wrapper around the SDXL diffusers pipeline.

    The model is loaded on the first call to `generate()` (or via `load()`),
    so constructing the object is cheap and import-safe.
    """

    def __init__(
        self,
        model_id: str = SDXL_BASE,
        refiner_id: str | None = None,
        device: str | None = None,
        dtype: str = "auto",
        enable_cpu_offload: bool = False,
        enable_attention_slicing: bool = False,
        scheduler: str | None = None,
        variant: str | None = "fp16",
    ) -> None:
        self.model_id = model_id
        self.refiner_id = refiner_id
        self.device = device or self._auto_device()
        self.dtype_str = dtype
        self.enable_cpu_offload = enable_cpu_offload
        self.enable_attention_slicing = enable_attention_slicing
        self.scheduler = scheduler
        self.variant = variant

        self._pipe = None  # base pipeline (lazy)
        self._refiner = None  # refiner pipeline (lazy)

    # -- device / dtype helpers --------------------------------------------- #
    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
        except ImportError:
            return "cpu"
        if torch.cuda.is_available():
            return "cuda"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return "mps"
        return "cpu"

    def _resolve_dtype(self):
        import torch

        if self.dtype_str == "auto":
            # fp16 only makes sense on CUDA; CPU/MPS use fp32 for stability.
            return torch.float16 if self.device == "cuda" else torch.float32
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
            self.dtype_str
        ]

    def _apply_scheduler(self, pipe) -> None:
        if not self.scheduler:
            return
        from diffusers import (
            DPMSolverMultistepScheduler,
            EulerAncestralDiscreteScheduler,
            EulerDiscreteScheduler,
        )

        registry = {
            "dpm++": DPMSolverMultistepScheduler,
            "euler": EulerDiscreteScheduler,
            "euler_a": EulerAncestralDiscreteScheduler,
        }
        cls = registry.get(self.scheduler.lower())
        if cls is None:
            log.warning("Unknown scheduler %r; keeping pipeline default.", self.scheduler)
            return
        pipe.scheduler = cls.from_config(pipe.scheduler.config)
        log.info("Using %s scheduler.", cls.__name__)

    # -- loading ------------------------------------------------------------ #
    def load(self) -> None:
        """Load the base (and optional refiner) pipeline onto the device."""
        if self._pipe is not None:
            return
        import torch  # noqa: F401  (ensures clear error if torch missing)
        from diffusers import StableDiffusionXLPipeline

        dtype = self._resolve_dtype()
        log.info("Loading %s (device=%s, dtype=%s)", self.model_id, self.device, dtype)

        load_kwargs: dict[str, Any] = {"torch_dtype": dtype, "use_safetensors": True}
        if self.variant and dtype.__str__() == "torch.float16":
            load_kwargs["variant"] = self.variant

        pipe = StableDiffusionXLPipeline.from_pretrained(self.model_id, **load_kwargs)
        self._apply_scheduler(pipe)

        if self.enable_cpu_offload and self.device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(self.device)
        if self.enable_attention_slicing:
            pipe.enable_attention_slicing()

        self._pipe = pipe

        if self.refiner_id:
            from diffusers import StableDiffusionXLImg2ImgPipeline

            log.info("Loading refiner %s", self.refiner_id)
            refiner = StableDiffusionXLImg2ImgPipeline.from_pretrained(
                self.refiner_id,
                text_encoder_2=pipe.text_encoder_2,
                vae=pipe.vae,
                torch_dtype=dtype,
                use_safetensors=True,
            )
            if self.enable_cpu_offload and self.device == "cuda":
                refiner.enable_model_cpu_offload()
            else:
                refiner = refiner.to(self.device)
            self._refiner = refiner

    # -- generation --------------------------------------------------------- #
    def _make_generators(self, seed: int | None, n: int):
        """Build per-image torch.Generators and the realized seed list."""
        import torch

        if seed is None:
            # Derive reproducible-but-arbitrary seeds without Math.random-style
            # nondeterminism: use torch's own RNG to draw them.
            seeds = torch.randint(0, 2**31 - 1, (n,)).tolist()
        else:
            seeds = [seed + i for i in range(n)]
        gens = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]
        return gens, seeds

    def generate(self, config: GenerationConfig) -> GenerationResult:
        """Run text-to-image generation for the given config."""
        self.load()
        generators, seeds = self._make_generators(config.seed, config.num_images)

        use_refiner = bool(self._refiner) and config.refiner_strength > 0
        # When refining, base produces latents; otherwise final images directly.
        base_kwargs: dict[str, Any] = {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt or None,
            "num_inference_steps": config.num_inference_steps,
            "guidance_scale": config.guidance_scale,
            "width": config.width,
            "height": config.height,
            "num_images_per_prompt": config.num_images,
            "generator": generators if config.num_images > 1 else generators[0],
        }

        log.info(
            "Generating %d image(s): steps=%d cfg=%.1f size=%dx%d refiner=%s",
            config.num_images,
            config.num_inference_steps,
            config.guidance_scale,
            config.width,
            config.height,
            use_refiner,
        )

        if use_refiner:
            split = config.refiner_strength
            base_kwargs["denoising_end"] = 1.0 - split
            base_kwargs["output_type"] = "latent"
            latents = self._pipe(**base_kwargs).images
            images = self._refiner(
                prompt=config.prompt,
                negative_prompt=config.negative_prompt or None,
                image=latents,
                num_inference_steps=config.num_inference_steps,
                denoising_start=1.0 - split,
                guidance_scale=config.guidance_scale,
                generator=generators if config.num_images > 1 else generators[0],
            ).images
        else:
            images = self._pipe(**base_kwargs).images

        return GenerationResult(
            images=images,
            config=config,
            seeds=seeds,
            model_id=self.model_id,
            metadata={"device": self.device, "scheduler": self.scheduler or "default"},
        )

    def generate_from_template(
        self,
        category: str,
        *,
        steps: int = 30,
        guidance_scale: float = 7.5,
        seed: int | None = None,
        num_images: int = 1,
        width: int = 1024,
        height: int = 1024,
        style_modifier: str | None = None,
        **slots: str,
    ) -> GenerationResult:
        """
        Generate directly from a fashion template (e.g. "dress", "ethnic").

        Template slots (garment, fabric, color, style, setting) are passed as
        keyword arguments; unspecified slots use the template defaults.
        """
        prompt, negative = build_prompt(
            category, style_modifier=style_modifier, **slots
        )
        log.info("[%s] prompt: %s", category, prompt)
        return self.generate(
            GenerationConfig(
                prompt=prompt,
                negative_prompt=negative,
                num_inference_steps=steps,
                guidance_scale=guidance_scale,
                seed=seed,
                num_images=num_images,
                width=width,
                height=height,
            )
        )


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _build_cli() -> "argparse.ArgumentParser":
    import argparse

    p = argparse.ArgumentParser(description="Generate fashion images with SDXL.")
    p.add_argument("--prompt", help="Raw prompt (overrides --template).")
    p.add_argument("--template", help="Fashion category, e.g. dress, ethnic.")
    p.add_argument("--negative", default="", help="Negative prompt (raw mode).")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--num", type=int, default=1, help="Images to generate.")
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--out", default="data/processed/outputs")
    p.add_argument("--prefix", default="sdxl")
    p.add_argument("--scheduler", default=None, choices=[None, "dpm++", "euler", "euler_a"])
    p.add_argument("--cpu-offload", action="store_true")
    # template slot overrides
    for slot in ("garment", "fabric", "color", "style", "setting"):
        p.add_argument(f"--{slot}", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(message)s")
    args = _build_cli().parse_args(argv)

    gen = SDXLGenerator(scheduler=args.scheduler, enable_cpu_offload=args.cpu_offload)

    if args.prompt:
        result = gen.generate(
            GenerationConfig(
                prompt=args.prompt,
                negative_prompt=args.negative,
                num_inference_steps=args.steps,
                guidance_scale=args.guidance,
                seed=args.seed,
                num_images=args.num,
                width=args.width,
                height=args.height,
            )
        )
    elif args.template:
        slots = {
            k: getattr(args, k)
            for k in ("garment", "fabric", "color", "style", "setting")
            if getattr(args, k)
        }
        result = gen.generate_from_template(
            args.template,
            steps=args.steps,
            guidance_scale=args.guidance,
            seed=args.seed,
            num_images=args.num,
            width=args.width,
            height=args.height,
            **slots,
        )
    else:
        _build_cli().error("Provide either --prompt or --template.")

    result.save(args.out, prefix=args.prefix)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
