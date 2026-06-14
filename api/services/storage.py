"""
Output/upload storage with path-traversal-safe resolution.

Generated images are written under `settings.output_dir/<task_id>/` and served
back by relative path. `resolve_output` guarantees a requested relative path
stays inside the output root.
"""

from __future__ import annotations

from pathlib import Path

from api.core.config import settings


def output_root() -> Path:
    root = Path(settings.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def upload_root() -> Path:
    root = Path(settings.upload_dir)
    root.mkdir(parents=True, exist_ok=True)
    return root


def save_images(images: list, prefix: str, task_id: str) -> list[str]:
    """Save images under <output>/<task_id>/, returning relative paths."""
    folder = output_root() / task_id
    folder.mkdir(parents=True, exist_ok=True)
    rels: list[str] = []
    for i, img in enumerate(images):
        rel = f"{task_id}/{prefix}_{i}.png"
        img.save(output_root() / rel)
        rels.append(rel)
    return rels


def save_upload(data: bytes, task_id: str, filename: str) -> Path:
    """Persist an uploaded file; returns the absolute path."""
    suffix = Path(filename).suffix or ".png"
    path = upload_root() / f"{task_id}{suffix}"
    path.write_bytes(data)
    return path


def resolve_output(rel_path: str) -> Path:
    """
    Resolve a relative output path to an absolute one, rejecting any path that
    escapes the output root (path traversal guard).
    """
    root = output_root().resolve()
    candidate = (root / rel_path).resolve()
    if root != candidate and root not in candidate.parents:
        raise ValueError("Path escapes the output directory.")
    if not candidate.is_file():
        raise FileNotFoundError(rel_path)
    return candidate
