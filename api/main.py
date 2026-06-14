"""FastAPI application entrypoint for the AI-Powered Fashion Design Assistant."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.core.config import settings
from api.routes import generation, recommend, tasks
from api.services.storage import output_root, upload_root

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")

app = FastAPI(
    title="AI-Powered Fashion Design Assistant",
    description=(
        "Generate, refine, and explore fashion designs with AI. "
        "Heavy generation runs asynchronously via Celery/Redis; poll /tasks/{id}."
    ),
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Async generation (text2image, sketch2design) + sync retrieval (recommend, wardrobe).
app.include_router(generation.router, prefix="/api/v1")
app.include_router(recommend.router, prefix="/api/v1")
app.include_router(tasks.router, prefix="/api/v1")


@app.on_event("startup")
def _ensure_dirs() -> None:
    output_root()
    upload_root()
    logging.getLogger("api").info(
        "API ready. Output=%s Upload=%s Broker=%s",
        settings.output_dir, settings.upload_dir, settings.broker_url,
    )


@app.get("/health", tags=["system"])
def health_check() -> dict[str, str]:
    """Liveness probe."""
    return {"status": "ok"}


@app.get("/", tags=["system"])
def root() -> dict[str, object]:
    """Service index with the available endpoints."""
    return {
        "service": "fashion-design-assistant",
        "version": "0.1.0",
        "endpoints": {
            "text2image": "POST /api/v1/generate/text2image  (async)",
            "sketch2design": "POST /api/v1/generate/sketch2design  (async, multipart)",
            "style_recommend": "POST /api/v1/recommend/style  (sync)",
            "style_recommend_image": "POST /api/v1/recommend/style/image  (sync, multipart)",
            "wardrobe": "POST /api/v1/wardrobe  (sync)",
            "task_status": "GET /api/v1/tasks/{task_id}",
            "task_image": "GET /api/v1/tasks/{task_id}/image/{index}",
        },
    }
