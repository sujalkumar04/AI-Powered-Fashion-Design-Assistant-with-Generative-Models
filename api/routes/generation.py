"""Async generation endpoints: text-to-image and sketch-to-design."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from api.core.config import settings
from api.core.rate_limit import RateLimiter
from api.schemas.generation import Text2ImageRequest, TaskSubmitResponse
from api.services.nsfw import check_prompt
from api.services.storage import save_upload
from api.worker.celery_app import celery_app

router = APIRouter(prefix="/generate", tags=["generation"])

_limit = RateLimiter(
    times=settings.rate_limit_per_minute, seconds=settings.rate_limit_window_seconds
)


def _submit(task_name: str, kwargs: dict) -> TaskSubmitResponse:
    async_result = celery_app.send_task(task_name, kwargs=kwargs)
    return TaskSubmitResponse(
        task_id=async_result.id,
        status="queued",
        poll_url=f"/tasks/{async_result.id}",
    )


@router.post("/text2image", response_model=TaskSubmitResponse,
             status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(_limit)])
def text2image(req: Text2ImageRequest) -> TaskSubmitResponse:
    """Queue a text-to-image generation; returns a task id to poll."""
    banned = check_prompt(req.prompt)
    if banned:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Prompt rejected by content policy (terms: {', '.join(banned)}).",
        )
    return _submit("tasks.text2image", req.model_dump())


@router.post("/sketch2design", response_model=TaskSubmitResponse,
             status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(_limit)])
async def sketch2design(
    sketch: UploadFile = File(..., description="Hand-drawn sketch image."),
    category: str = Form("dress"),
    color: str | None = Form(None),
    fabric: str | None = Form(None),
    style_modifier: str | None = Form(None),
    num_inference_steps: int = Form(35),
    guidance_scale: float = Form(7.5),
    sketch_scale: float = Form(0.8),
    seed: int | None = Form(None),
) -> TaskSubmitResponse:
    """Queue a sketch-to-design generation from an uploaded sketch image."""
    if sketch.content_type and not sketch.content_type.startswith("image/"):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must be an image.",
        )
    data = await sketch.read()
    if not data:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Empty upload.")

    task_id = str(uuid.uuid4())
    path = save_upload(data, task_id, sketch.filename or "sketch.png")

    return _submit("tasks.sketch2design", {
        "sketch_path": str(path),
        "category": category,
        "color": color,
        "fabric": fabric,
        "style_modifier": style_modifier,
        "num_inference_steps": num_inference_steps,
        "guidance_scale": guidance_scale,
        "sketch_scale": sketch_scale,
        "seed": seed,
    })
