"""
Celery tasks for heavy generation work.

Each task: generate -> NSFW filter -> watermark -> persist, reporting coarse
progress via `update_state` so the API can expose a progress bar. Heavy imports
are kept inside the task bodies; the worker reuses the lazy generator singletons
from `app.services`, so models stay warm across tasks in the same worker.
"""

from __future__ import annotations

import logging

from api.core.config import settings
from api.worker.celery_app import celery_app

log = logging.getLogger("tasks")


def _progress(task, stage: str, pct: int) -> None:
    task.update_state(state="PROGRESS", meta={"stage": stage, "progress": pct})


def _postprocess(task, images: list) -> tuple[list, list[bool]]:
    """NSFW-filter then watermark a batch of PIL images."""
    from api.services.watermark import add_watermark

    flags = [False] * len(images)
    if settings.enable_nsfw_filter:
        _progress(task, "nsfw_filter", 75)
        from api.services.nsfw import get_nsfw_filter

        images, flags = get_nsfw_filter().filter(images)
    if settings.enable_watermark:
        _progress(task, "watermark", 88)
        images = [add_watermark(im, settings.watermark_text) for im in images]
    return images, flags


@celery_app.task(bind=True, name="tasks.text2image")
def text2image(
    self,
    prompt: str,
    negative_prompt: str = "",
    num_inference_steps: int = 30,
    guidance_scale: float = 7.5,
    width: int = 1024,
    height: int = 1024,
    num_images: int = 1,
    seed: int | None = None,
) -> dict:
    from app.services import get_base_generator
    from api.services.storage import save_images
    from pipelines.inference.sdxl_generator import GenerationConfig

    _progress(self, "loading_model", 10)
    gen = get_base_generator()

    _progress(self, "generating", 35)
    result = gen.generate(GenerationConfig(
        prompt=prompt, negative_prompt=negative_prompt,
        num_inference_steps=num_inference_steps, guidance_scale=guidance_scale,
        width=width, height=height, num_images=num_images, seed=seed,
    ))

    images, flags = _postprocess(self, result.images)

    _progress(self, "saving", 95)
    paths = save_images(images, prefix="text2image", task_id=self.request.id)
    return {
        "images": paths,
        "seeds": result.seeds,
        "prompt": result.config.prompt,
        "nsfw_flagged": flags,
        "model_id": result.model_id,
    }


@celery_app.task(bind=True, name="tasks.sketch2design")
def sketch2design(
    self,
    sketch_path: str,
    category: str = "dress",
    color: str | None = None,
    fabric: str | None = None,
    style_modifier: str | None = None,
    num_inference_steps: int = 35,
    guidance_scale: float = 7.5,
    sketch_scale: float = 0.8,
    seed: int | None = None,
) -> dict:
    from app.services import get_sketch_generator
    from api.services.storage import save_images
    from pipelines.inference.sketch_to_design import sketch_to_design

    _progress(self, "loading_model", 10)
    gen = get_sketch_generator()

    _progress(self, "generating", 35)
    result = sketch_to_design(
        sketch=sketch_path, category=category, color=color, fabric=fabric,
        style_modifier=style_modifier, steps=num_inference_steps,
        guidance_scale=guidance_scale, sketch_scale=sketch_scale, seed=seed,
        generator=gen,
    )

    images, flags = _postprocess(self, result.images)

    _progress(self, "saving", 95)
    paths = save_images(images, prefix="sketch2design", task_id=self.request.id)
    return {
        "images": paths,
        "seeds": result.seeds,
        "prompt": result.config.prompt,
        "nsfw_flagged": flags,
        "model_id": result.model_id,
    }
