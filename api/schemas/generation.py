"""Pydantic request/response schemas for the API."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field


# --------------------------------------------------------------------------- #
# Generation requests
# --------------------------------------------------------------------------- #
class Text2ImageRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=2000)
    negative_prompt: str = Field("", max_length=2000)
    num_inference_steps: int = Field(30, ge=1, le=150)
    guidance_scale: float = Field(7.5, ge=0, le=30)
    width: int = Field(1024, ge=256, le=2048)
    height: int = Field(1024, ge=256, le=2048)
    num_images: int = Field(1, ge=1, le=4)
    seed: int | None = None


class SketchToDesignParams(BaseModel):
    """Form fields accompanying the uploaded sketch (multipart)."""

    category: str = "dress"
    color: str | None = None
    fabric: str | None = None
    style_modifier: str | None = None
    num_inference_steps: int = Field(35, ge=1, le=150)
    guidance_scale: float = Field(7.5, ge=0, le=30)
    sketch_scale: float = Field(0.8, ge=0.1, le=2.0)
    seed: int | None = None


# --------------------------------------------------------------------------- #
# Recommendation requests
# --------------------------------------------------------------------------- #
class StyleRecommendRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=500)
    k: int = Field(5, ge=1, le=20)
    chroma_dir: str | None = None


class WardrobeRequest(BaseModel):
    occasion: str = Field(..., min_length=1, max_length=200)
    body_type: str = Field("", max_length=60)
    preferences: str = Field("", max_length=500)
    category: str | None = None
    k: int = Field(5, ge=1, le=20)
    chroma_dir: str | None = None


# --------------------------------------------------------------------------- #
# Responses
# --------------------------------------------------------------------------- #
class TaskSubmitResponse(BaseModel):
    task_id: str
    status: str = "queued"
    poll_url: str


class TaskStatusResponse(BaseModel):
    task_id: str
    status: str  # PENDING | PROGRESS | SUCCESS | FAILURE
    progress: int = 0
    stage: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None


class RecommendationItem(BaseModel):
    rank: int
    similarity: float
    category: str = ""
    silhouette: str = ""
    color_palette: list[str] = Field(default_factory=list)
    occasion: str = ""
    texture: str = ""
    image_path: str = ""
    description: str = ""


class RecommendResponse(BaseModel):
    query: str
    count: int
    results: list[RecommendationItem]


class ErrorResponse(BaseModel):
    detail: str
