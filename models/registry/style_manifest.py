"""
Brand-style LoRA registry.

A tiny JSON manifest that records every trained LoRA adapter so the inference
layer can discover, load, and swap brand aesthetics by name or trigger token.

Shared by the trainer (writes entries) and the runtime style library (reads
them). Pure-python / no heavy deps so it is import-safe everywhere.

Manifest shape
--------------
    {
      "version": 1,
      "styles": {
        "acme": {
          "trigger_token": "<acme-style>",
          "adapter_path": "models/checkpoints/acme",
          "weight_name": "pytorch_lora_weights.safetensors",
          "base_model": "stabilityai/stable-diffusion-xl-base-1.0",
          "rank": 16,
          "weight": 1.0
        }
      }
    }
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_MANIFEST = Path("models/registry/styles.json")


@dataclass
class StyleEntry:
    """One registered brand-style adapter."""

    name: str
    trigger_token: str
    adapter_path: str
    base_model: str
    rank: int = 16
    weight: float = 1.0
    weight_name: str = "pytorch_lora_weights.safetensors"

    def to_dict(self) -> dict:
        d = asdict(self)
        d.pop("name")  # name is the dict key in the manifest
        return d


def load_manifest(path: str | Path = DEFAULT_MANIFEST) -> dict:
    """Load the manifest, returning an empty skeleton if it does not exist."""
    p = Path(path)
    if not p.exists():
        return {"version": 1, "styles": {}}
    data = json.loads(p.read_text(encoding="utf-8"))
    data.setdefault("styles", {})
    return data


def save_manifest(data: dict, path: str | Path = DEFAULT_MANIFEST) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, indent=2), encoding="utf-8")


def add_style(entry: StyleEntry, path: str | Path = DEFAULT_MANIFEST) -> None:
    """Insert/overwrite a style entry and persist the manifest."""
    data = load_manifest(path)
    data["styles"][entry.name] = entry.to_dict()
    save_manifest(data, path)


def get_style(name: str, path: str | Path = DEFAULT_MANIFEST) -> StyleEntry | None:
    data = load_manifest(path)
    raw = data["styles"].get(name)
    if raw is None:
        return None
    return StyleEntry(name=name, **raw)


def list_styles(path: str | Path = DEFAULT_MANIFEST) -> list[StyleEntry]:
    data = load_manifest(path)
    return [StyleEntry(name=n, **e) for n, e in data["styles"].items()]
