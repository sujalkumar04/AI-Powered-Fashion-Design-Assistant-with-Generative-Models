"""Task progress tracking and result/image retrieval."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, status
from fastapi.responses import FileResponse

from api.schemas.generation import TaskStatusResponse
from api.services.storage import resolve_output
from api.worker.celery_app import celery_app

router = APIRouter(prefix="/tasks", tags=["tasks"])

# Coarse progress for terminal states.
_TERMINAL_PROGRESS = {"SUCCESS": 100, "FAILURE": 100}


@router.get("/{task_id}", response_model=TaskStatusResponse)
def get_task(task_id: str) -> TaskStatusResponse:
    """Return status + progress (and result when finished) for a task."""
    from celery.result import AsyncResult

    res = AsyncResult(task_id, app=celery_app)
    state = res.state
    resp = TaskStatusResponse(task_id=task_id, status=state)

    if state == "PROGRESS" and isinstance(res.info, dict):
        resp.progress = int(res.info.get("progress", 0))
        resp.stage = res.info.get("stage")
    elif state == "SUCCESS":
        resp.progress = 100
        resp.stage = "done"
        resp.result = res.result if isinstance(res.result, dict) else {"value": res.result}
    elif state == "FAILURE":
        resp.progress = 100
        resp.stage = "failed"
        resp.error = str(res.info)
    return resp


@router.get("/{task_id}/image/{index}")
def get_task_image(task_id: str, index: int):
    """Serve a generated image file for a completed task."""
    from celery.result import AsyncResult

    res = AsyncResult(task_id, app=celery_app)
    if res.state != "SUCCESS":
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            f"Task not complete (state={res.state}).")
    result = res.result or {}
    images = result.get("images", [])
    if index < 0 or index >= len(images):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Image index out of range.")
    try:
        path = resolve_output(images[index])
    except (ValueError, FileNotFoundError) as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from exc
    return FileResponse(path, media_type="image/png")
