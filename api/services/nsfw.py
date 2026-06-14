"""
NSFW filtering — two layers.

1. Prompt-level (cheap, runs in the API process): a keyword blocklist rejects
   obviously disallowed text-to-image prompts before any work is queued.
2. Image-level (runs in the Celery worker, which has torch): the Stable
   Diffusion safety checker blacks out images flagged as unsafe and returns a
   per-image flag.

The image checker is lazily loaded and cached. If it cannot be loaded, it fails
*open* with a warning (returns images unchanged, flags False) so generation is
not silently blocked — log monitoring should catch the warning.
"""

from __future__ import annotations

import logging

log = logging.getLogger("nsfw")

# Minimal prompt blocklist (extend per policy). Word-boundary-ish substring match.
BANNED_TERMS: set[str] = {
    "nude", "naked", "nsfw", "porn", "explicit", "nipple", "genital",
    "sex", "erotic", "fetish", "lingerie shoot", "underage", "child",
}


def check_prompt(prompt: str) -> list[str]:
    """Return the list of banned terms found in `prompt` (empty = clean)."""
    low = prompt.lower()
    return sorted({t for t in BANNED_TERMS if t in low})


class NSFWFilter:
    """Lazily-loaded Stable Diffusion safety checker."""

    def __init__(self) -> None:
        self._checker = None
        self._processor = None
        self._available: bool | None = None

    def _load(self) -> bool:
        if self._available is not None:
            return self._available
        try:
            from diffusers.pipelines.stable_diffusion.safety_checker import (
                StableDiffusionSafetyChecker,
            )
            from transformers import CLIPImageProcessor

            self._processor = CLIPImageProcessor.from_pretrained(
                "openai/clip-vit-base-patch32"
            )
            self._checker = StableDiffusionSafetyChecker.from_pretrained(
                "CompVis/stable-diffusion-safety-checker"
            ).eval()
            self._available = True
        except Exception as exc:  # noqa: BLE001 — fail open
            log.warning("NSFW image checker unavailable (%s); skipping image filter.",
                        type(exc).__name__)
            self._available = False
        return self._available

    def filter(self, images: list) -> tuple[list, list[bool]]:
        """
        Run the safety checker.

        Returns (possibly-blacked-out images, per-image nsfw flags).
        """
        if not images or not self._load():
            return images, [False] * len(images)

        import numpy as np
        from PIL import Image

        np_images = [np.array(im.convert("RGB")) for im in images]
        safety_input = self._processor(images, return_tensors="pt")
        checked, has_nsfw = self._checker(
            images=np_images, clip_input=safety_input.pixel_values
        )
        out = [
            arr if isinstance(arr, Image.Image) else Image.fromarray(arr)
            for arr in checked
        ]
        return out, [bool(x) for x in has_nsfw]


_filter: NSFWFilter | None = None


def get_nsfw_filter() -> NSFWFilter:
    global _filter
    if _filter is None:
        _filter = NSFWFilter()
    return _filter
