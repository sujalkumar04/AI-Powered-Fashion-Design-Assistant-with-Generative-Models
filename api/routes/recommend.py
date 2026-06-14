"""Synchronous retrieval endpoints: style recommendation and wardrobe generation."""

from __future__ import annotations

import uuid

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile, status

from api.core.config import settings
from api.core.rate_limit import RateLimiter
from api.schemas.generation import (
    RecommendationItem,
    RecommendResponse,
    StyleRecommendRequest,
    WardrobeRequest,
)
from api.services.storage import save_upload

router = APIRouter(tags=["recommendation"])

_limit = RateLimiter(
    times=settings.rate_limit_per_minute, seconds=settings.rate_limit_window_seconds
)


def _to_items(results: list[dict]) -> list[RecommendationItem]:
    return [RecommendationItem(**r) for r in results]


def _index(chroma_dir: str | None):
    from app.services import get_style_index

    return get_style_index(chroma_dir or settings.chroma_dir)


@router.post("/recommend/style", response_model=RecommendResponse,
             dependencies=[Depends(_limit)])
def recommend_style(req: StyleRecommendRequest) -> RecommendResponse:
    """Top-k similar styles for a text query (CLIP + Chroma retrieval)."""
    try:
        results = _index(req.chroma_dir).query_text(req.query, k=req.k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            f"Retrieval failed: {exc}") from exc
    return RecommendResponse(query=req.query, count=len(results), results=_to_items(results))


@router.post("/recommend/style/image", response_model=RecommendResponse,
             dependencies=[Depends(_limit)])
async def recommend_style_by_image(
    image: UploadFile = File(...),
    k: int = Form(5),
    chroma_dir: str | None = Form(None),
) -> RecommendResponse:
    """Top-k similar styles for an uploaded query image."""
    if image.content_type and not image.content_type.startswith("image/"):
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "File must be an image.")
    data = await image.read()
    path = save_upload(data, str(uuid.uuid4()), image.filename or "query.png")
    try:
        results = _index(chroma_dir).query_image(str(path), k=k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            f"Retrieval failed: {exc}") from exc
    return RecommendResponse(query=f"[image:{image.filename}]", count=len(results),
                             results=_to_items(results))


@router.post("/wardrobe", response_model=RecommendResponse,
             dependencies=[Depends(_limit)])
def wardrobe(req: WardrobeRequest) -> RecommendResponse:
    """Outfit recommendations from occasion + body type + preferences."""
    from app.services import build_wardrobe_query

    query = build_wardrobe_query(req.occasion, req.body_type, req.preferences, req.category)
    try:
        results = _index(req.chroma_dir).query_text(query, k=req.k)
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            f"Retrieval failed: {exc}") from exc
    return RecommendResponse(query=query, count=len(results), results=_to_items(results))
