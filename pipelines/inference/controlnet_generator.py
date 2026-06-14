"""
ControlNet-conditioned SDXL generation (sketch / pose / depth).

Extends the text-to-image stack with structural conditioning so a generated
garment follows a control signal — a hand-drawn sketch, a body pose, or a depth
map. Supports single- and multi-ControlNet generation.

Reuses `GenerationConfig` / `GenerationResult` from `sdxl_generator`, so prompt /
negative / steps / guidance / seed / saving all behave identically.

Control types
-------------
  sketch : scribble/lineart ControlNet — turns line art into rendered garments
  pose   : OpenPose ControlNet — constrains body pose
  depth  : depth ControlNet — constrains 3D structure / drape

Preprocessing
-------------
Each control type has a preprocessor that converts a raw input image into the
control map the ControlNet expects. Preprocessors prefer `controlnet_aux`
detectors and fall back to lightweight OpenCV/PIL implementations where possible
(canny, raw sketch), so the module is usable without the full aux stack.

Example
-------
    from pipelines.inference.controlnet_generator import (
        ControlNetGenerator, ControlInput,
    )
    from pipelines.inference.sdxl_generator import GenerationConfig

    gen = ControlNetGenerator()
    result = gen.generate(
        GenerationConfig(prompt="a flowing red silk evening gown, editorial",
                         negative_prompt="blurry, deformed", seed=7),
        controls=[ControlInput("sketch", "sketches/gown.png",
                               conditioning_scale=0.8)],
    )
    result.save("data/processed/outputs", prefix="ctrl_gown")
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any, Sequence

from pipelines.inference.sdxl_generator import GenerationConfig, GenerationResult

if TYPE_CHECKING:
    from PIL.Image import Image

log = logging.getLogger("controlnet")

SDXL_BASE = "stabilityai/stable-diffusion-xl-base-1.0"
SDXL_VAE_FIX = "madebyollin/sdxl-vae-fp16-fix"  # avoids fp16 VAE NaNs on SDXL
AUX_ANNOTATORS = "lllyasviel/Annotators"


# --------------------------------------------------------------------------- #
# Control type registry
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ControlSpec:
    """Static description of a control type."""

    name: str
    controlnet_id: str
    default_scale: float
    description: str


CONTROL_REGISTRY: dict[str, ControlSpec] = {
    "sketch": ControlSpec(
        name="sketch",
        controlnet_id="xinsir/controlnet-scribble-sdxl-1.0",
        default_scale=0.8,
        description="Scribble/lineart conditioning for hand-drawn sketches.",
    ),
    "canny": ControlSpec(
        name="canny",
        controlnet_id="diffusers/controlnet-canny-sdxl-1.0",
        default_scale=0.7,
        description="Canny-edge conditioning (crisp outlines).",
    ),
    "pose": ControlSpec(
        name="pose",
        controlnet_id="thibaud/controlnet-openpose-sdxl-1.0",
        default_scale=0.8,
        description="OpenPose body-pose conditioning.",
    ),
    "depth": ControlSpec(
        name="depth",
        controlnet_id="diffusers/controlnet-depth-sdxl-1.0",
        default_scale=0.7,
        description="Depth-map conditioning for 3D structure / drape.",
    ),
}


def list_control_types() -> list[str]:
    return sorted(CONTROL_REGISTRY)


# --------------------------------------------------------------------------- #
# Control input
# --------------------------------------------------------------------------- #
@dataclass
class ControlInput:
    """
    One control signal for a generation request.

    Parameters
    ----------
    control_type
        One of `list_control_types()`.
    image
        Path to (or a PIL.Image of) the raw conditioning image.
    conditioning_scale
        ControlNet strength. None -> the control type's default.
    guidance_start / guidance_end
        Fraction of the denoising schedule over which this control is active
        (0..1). Useful to let structure guide early steps then release detail.
    preprocess
        If True, run the control type's detector to build the control map.
        If False, treat `image` as an already-prepared control map.
    invert_sketch
        For raw (no-aux) sketch handling: invert so dark pencil lines become
        bright lines on a dark field (what scribble ControlNets expect).
    """

    control_type: str
    image: "str | Path | Image"
    conditioning_scale: float | None = None
    guidance_start: float = 0.0
    guidance_end: float = 1.0
    preprocess: bool = True
    invert_sketch: bool = True

    def spec(self) -> ControlSpec:
        key = self.control_type.strip().lower()
        if key not in CONTROL_REGISTRY:
            raise KeyError(
                f"Unknown control type {self.control_type!r}. "
                f"Available: {', '.join(list_control_types())}"
            )
        return CONTROL_REGISTRY[key]

    def scale(self) -> float:
        return (
            self.conditioning_scale
            if self.conditioning_scale is not None
            else self.spec().default_scale
        )


# --------------------------------------------------------------------------- #
# Preprocessors
# --------------------------------------------------------------------------- #
def _load_rgb(image: "str | Path | Image") -> "Image":
    from PIL import Image as PILImage

    if isinstance(image, (str, Path)):
        return PILImage.open(image).convert("RGB")
    return image.convert("RGB")


class Preprocessors:
    """Lazily-built, cached control-map detectors."""

    def __init__(self, device: str) -> None:
        self.device = device
        self._cache: dict[str, Any] = {}

    # -- canny (OpenCV, no aux needed) ------------------------------------- #
    def canny(self, image: "Image", low: int = 100, high: int = 200) -> "Image":
        import cv2
        import numpy as np
        from PIL import Image as PILImage

        arr = np.array(image.convert("RGB"))
        edges = cv2.Canny(arr, low, high)
        edges = edges[:, :, None].repeat(3, axis=2)
        return PILImage.fromarray(edges)

    # -- sketch (PidiNet scribble if available, else raw lineart) ---------- #
    def sketch(self, image: "Image", invert: bool = True) -> "Image":
        try:
            from controlnet_aux import PidiNetDetector

            det = self._cache.get("pidinet")
            if det is None:
                det = PidiNetDetector.from_pretrained(AUX_ANNOTATORS).to(self.device)
                self._cache["pidinet"] = det
            # scribble=True yields cleaner, sparser lines suited to sketches.
            return det(image, scribble=True)
        except Exception as exc:  # noqa: BLE001 — aux optional; fall back
            log.warning(
                "controlnet_aux PidiNet unavailable (%s); using raw sketch path.",
                type(exc).__name__,
            )
            return self._raw_sketch(image, invert=invert)

    @staticmethod
    def _raw_sketch(image: "Image", invert: bool) -> "Image":
        """Grayscale + autocontrast; optionally invert to white-on-black."""
        from PIL import ImageOps

        gray = ImageOps.grayscale(image)
        gray = ImageOps.autocontrast(gray)
        if invert:
            gray = ImageOps.invert(gray)
        return gray.convert("RGB")

    # -- pose (OpenPose; requires aux) ------------------------------------- #
    def pose(self, image: "Image") -> "Image":
        try:
            from controlnet_aux import OpenposeDetector
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "Pose conditioning needs `controlnet_aux`. Install: pip install controlnet-aux"
            ) from exc
        det = self._cache.get("openpose")
        if det is None:
            det = OpenposeDetector.from_pretrained(AUX_ANNOTATORS)
            self._cache["openpose"] = det
        return det(image, hand_and_face=True)

    # -- depth (MiDaS; requires aux) --------------------------------------- #
    def depth(self, image: "Image") -> "Image":
        try:
            from controlnet_aux import MidasDetector
        except ImportError as exc:  # pragma: no cover
            raise SystemExit(
                "Depth conditioning needs `controlnet_aux`. Install: pip install controlnet-aux"
            ) from exc
        det = self._cache.get("midas")
        if det is None:
            det = MidasDetector.from_pretrained(AUX_ANNOTATORS).to(self.device)
            self._cache["midas"] = det
        return det(image)

    # -- dispatch ----------------------------------------------------------- #
    def run(self, control: ControlInput, size: tuple[int, int]) -> "Image":
        raw = _load_rgb(control.image)
        if not control.preprocess:
            control_map = raw
        elif control.control_type == "sketch":
            control_map = self.sketch(raw, invert=control.invert_sketch)
        elif control.control_type == "canny":
            control_map = self.canny(raw)
        elif control.control_type == "pose":
            control_map = self.pose(raw)
        elif control.control_type == "depth":
            control_map = self.depth(raw)
        else:  # pragma: no cover — guarded by ControlInput.spec()
            control_map = raw
        return control_map.convert("RGB").resize(size)


# --------------------------------------------------------------------------- #
# Generator
# --------------------------------------------------------------------------- #
class ControlNetGenerator:
    """ControlNet-conditioned SDXL pipeline with lazy model loading."""

    def __init__(
        self,
        base_model: str = SDXL_BASE,
        device: str | None = None,
        dtype: str = "auto",
        enable_cpu_offload: bool = False,
        use_vae_fix: bool = True,
    ) -> None:
        self.base_model = base_model
        self.device = device or self._auto_device()
        self.dtype_str = dtype
        self.enable_cpu_offload = enable_cpu_offload
        self.use_vae_fix = use_vae_fix

        self._pipe = None
        self._loaded_types: tuple[str, ...] = ()
        self._controlnets: dict[str, Any] = {}
        self._pre = Preprocessors(self.device)

    # -- device / dtype ----------------------------------------------------- #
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
            return torch.float16 if self.device == "cuda" else torch.float32
        return {"fp16": torch.float16, "bf16": torch.bfloat16, "fp32": torch.float32}[
            self.dtype_str
        ]

    # -- loading ------------------------------------------------------------ #
    def _load_controlnet(self, control_type: str, dtype):
        from diffusers import ControlNetModel

        if control_type in self._controlnets:
            return self._controlnets[control_type]
        spec = CONTROL_REGISTRY[control_type]
        log.info("Loading ControlNet '%s' -> %s", control_type, spec.controlnet_id)
        cn = ControlNetModel.from_pretrained(
            spec.controlnet_id, torch_dtype=dtype, use_safetensors=True
        )
        self._controlnets[control_type] = cn
        return cn

    def load(self, control_types: Sequence[str]) -> None:
        """(Re)build the pipeline for the given set of control types."""
        wanted = tuple(dict.fromkeys(t.lower() for t in control_types))  # dedup, order
        if self._pipe is not None and wanted == self._loaded_types:
            return

        import torch  # noqa: F401 — surface clear error if torch missing
        from diffusers import (
            AutoencoderKL,
            StableDiffusionXLControlNetPipeline,
        )

        dtype = self._resolve_dtype()
        nets = [self._load_controlnet(t, dtype) for t in wanted]
        controlnet = nets[0] if len(nets) == 1 else nets

        load_kwargs: dict[str, Any] = {
            "controlnet": controlnet,
            "torch_dtype": dtype,
            "use_safetensors": True,
        }
        if self.use_vae_fix and dtype.__str__() == "torch.float16":
            load_kwargs["vae"] = AutoencoderKL.from_pretrained(
                SDXL_VAE_FIX, torch_dtype=dtype
            )

        log.info("Loading %s with %d ControlNet(s): %s",
                 self.base_model, len(nets), ", ".join(wanted))
        pipe = StableDiffusionXLControlNetPipeline.from_pretrained(
            self.base_model, **load_kwargs
        )

        if self.enable_cpu_offload and self.device == "cuda":
            pipe.enable_model_cpu_offload()
        else:
            pipe = pipe.to(self.device)

        self._pipe = pipe
        self._loaded_types = wanted

    # -- generation --------------------------------------------------------- #
    def _make_generators(self, seed: int | None, n: int):
        import torch

        if seed is None:
            seeds = torch.randint(0, 2**31 - 1, (n,)).tolist()
        else:
            seeds = [seed + i for i in range(n)]
        gens = [torch.Generator(device=self.device).manual_seed(s) for s in seeds]
        return gens, seeds

    def prepare_controls(
        self, controls: Sequence[ControlInput], size: tuple[int, int]
    ) -> list["Image"]:
        """Run each control input's preprocessor, returning control maps."""
        maps = []
        for c in controls:
            c.spec()  # validate type early
            log.info("Preparing '%s' control map (scale=%.2f, %.2f-%.2f)",
                     c.control_type, c.scale(), c.guidance_start, c.guidance_end)
            maps.append(self._pre.run(c, size))
        return maps

    def generate(
        self,
        config: GenerationConfig,
        controls: Sequence[ControlInput],
        return_control_maps: bool = False,
    ) -> GenerationResult:
        """Run ControlNet-conditioned generation."""
        if not controls:
            raise ValueError("At least one ControlInput is required.")

        control_types = [c.control_type.lower() for c in controls]
        self.load(control_types)

        size = (config.width, config.height)
        control_maps = self.prepare_controls(controls, size)
        generators, seeds = self._make_generators(config.seed, config.num_images)

        scales = [c.scale() for c in controls]
        starts = [c.guidance_start for c in controls]
        ends = [c.guidance_end for c in controls]
        single = len(controls) == 1

        call_kwargs: dict[str, Any] = {
            "prompt": config.prompt,
            "negative_prompt": config.negative_prompt or None,
            "image": control_maps[0] if single else control_maps,
            "num_inference_steps": config.num_inference_steps,
            "guidance_scale": config.guidance_scale,
            "controlnet_conditioning_scale": scales[0] if single else scales,
            "control_guidance_start": starts[0] if single else starts,
            "control_guidance_end": ends[0] if single else ends,
            "num_images_per_prompt": config.num_images,
            "generator": generators if config.num_images > 1 else generators[0],
        }

        log.info(
            "Generating %d image(s): steps=%d cfg=%.1f size=%dx%d controls=%s",
            config.num_images, config.num_inference_steps, config.guidance_scale,
            config.width, config.height, "+".join(control_types),
        )
        images = self._pipe(**call_kwargs).images

        result = GenerationResult(
            images=images,
            config=config,
            seeds=seeds,
            model_id=f"{self.base_model}+controlnet[{'+'.join(self._loaded_types)}]",
            metadata={
                "device": self.device,
                "controls": [
                    {
                        "type": c.control_type,
                        "scale": c.scale(),
                        "guidance_start": c.guidance_start,
                        "guidance_end": c.guidance_end,
                    }
                    for c in controls
                ],
            },
        )
        if return_control_maps:
            result.metadata["_control_maps"] = control_maps
        return result
