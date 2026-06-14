"""
Backend bridge for the Gradio UI.

Wraps the generation / retrieval pipelines behind lazy-loading singletons and
plain handler functions that return UI-ready values. Heavy models load on first
use (not at import), and every handler catches errors so the UI surfaces a
friendly message instead of crashing.

Pure helpers (prompt/query building, body-type advice, result formatting) live
here too and are import-safe without gradio/torch, so they can be unit-tested.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any

log = logging.getLogger("app.services")

DEFAULT_CHROMA = os.environ.get("FASHION_CHROMA_DIR", "data/processed/chroma")

# --------------------------------------------------------------------------- #
# Lazy backend singletons (loaded once, reused across calls)
# --------------------------------------------------------------------------- #
_sketch_gen = None
_base_gen = None
_index_cache: dict[str, Any] = {}


def get_sketch_generator():
    global _sketch_gen
    if _sketch_gen is None:
        from pipelines.inference.controlnet_generator import ControlNetGenerator

        _sketch_gen = ControlNetGenerator()
    return _sketch_gen


def get_base_generator():
    global _base_gen
    if _base_gen is None:
        from pipelines.inference.sdxl_generator import SDXLGenerator

        _base_gen = SDXLGenerator()
    return _base_gen


def get_style_index(persist_dir: str = DEFAULT_CHROMA):
    if persist_dir not in _index_cache:
        from pipelines.retrieval.style_index import StyleIndex

        _index_cache[persist_dir] = StyleIndex(persist_dir)
    return _index_cache[persist_dir]


# --------------------------------------------------------------------------- #
# Pure helpers (no heavy deps)
# --------------------------------------------------------------------------- #
def _none_if_blank(value):
    if value is None:
        return None
    s = str(value).strip()
    return s or None


def _parse_seed(seed) -> int | None:
    try:
        s = int(seed)
    except (TypeError, ValueError):
        return None
    return None if s < 0 else s


def merge_palettes(palette_a: list[str], palette_b: list[str], blend: float) -> list[str]:
    """
    Interleave two palettes by blend weight (0 = all A, 1 = all B).

    Keeps a concise, de-duplicated ordered list.
    """
    total = max(len(palette_a), len(palette_b), 1)
    n_b = round(blend * total)
    n_a = total - n_b
    merged: list[str] = []
    for c in palette_a[:n_a] + palette_b[:n_b]:
        if c and c not in merged:
            merged.append(c)
    # Fallback: if rounding emptied one side, include leftovers.
    for c in palette_a + palette_b:
        if c and c not in merged:
            merged.append(c)
    return merged[:6]


def build_style_mix_prompt(
    palette_a: list[str],
    palette_b: list[str],
    blend: float,
    category: str,
    garment: str | None = None,
    fabric: str | None = None,
) -> tuple[str, str, list[str]]:
    """Return (prompt, negative, merged_palette) for a two-reference mix."""
    from pipelines.inference.fashion_prompts import build_prompt

    merged = merge_palettes(palette_a, palette_b, blend)
    color = ", ".join(merged) if merged else None
    prompt, negative = build_prompt(
        category,
        style_modifier="a fusion of two style references, cohesive design",
        color=color,
        garment=garment,
        fabric=fabric,
    )
    return prompt, negative, merged


# Body type -> flattering silhouette guidance (domain heuristics).
BODY_TYPE_ADVICE: dict[str, str] = {
    "Hourglass": "fitted waist, wrap silhouette, balanced proportions",
    "Pear / Triangle": "A-line, fit-and-flare, structured shoulders, statement neckline",
    "Apple / Round": "empire waist, flowing fabric, V-neck, vertical lines",
    "Rectangle": "peplum, belted waist, layering to create curves",
    "Inverted Triangle": "full or A-line skirt, wide-leg trousers, softer necklines",
    "Petite": "high-waisted, monochrome, vertical lines, cropped proportions",
    "Tall": "midi/maxi length, horizontal details, layering, bold prints",
}


def build_wardrobe_query(
    occasion: str,
    body_type: str,
    preferences: str,
    category: str | None = None,
) -> str:
    """Compose a natural-language retrieval query for the RAG index."""
    silhouette = BODY_TYPE_ADVICE.get(body_type, "")
    parts = []
    if category and category != "any":
        parts.append(category)
    parts.append(f"outfit for {occasion}" if occasion else "outfit")
    if silhouette:
        parts.append(silhouette)
    prefs = _none_if_blank(preferences)
    if prefs:
        parts.append(prefs)
    return ", ".join(parts)


def format_recommendations_md(
    results: list[dict], body_type: str = "", occasion: str = ""
) -> str:
    """Render retrieval results + styling advice as markdown."""
    if not results:
        return "_No matching styles found. Is the index built and populated?_"

    lines = ["### Recommended styles\n"]
    if body_type and body_type in BODY_TYPE_ADVICE:
        lines.append(f"**Styling tip for {body_type}:** {BODY_TYPE_ADVICE[body_type]}\n")
    lines.append("| # | Category | Silhouette | Colors | Occasion | Match |")
    lines.append("|---|----------|-----------|--------|----------|-------|")
    for r in results:
        colors = ", ".join(r.get("color_palette", [])) or "-"
        lines.append(
            f"| {r['rank']} | {r.get('category') or '?'} | "
            f"{r.get('silhouette') or '-'} | {colors} | "
            f"{r.get('occasion') or '-'} | {r.get('similarity', 0):.2f} |"
        )
    return "\n".join(lines)


# --------------------------------------------------------------------------- #
# Tab handlers (return UI-ready values; never raise)
# --------------------------------------------------------------------------- #
def sketch2design_handler(
    sketch, category, color, fabric, style_modifier,
    steps, guidance, sketch_scale, seed,
):
    """Sketch2Design: hand-drawn sketch -> rendered garment."""
    if sketch is None:
        return None, None, "⚠️ Please upload a sketch first."
    try:
        from pipelines.inference.sketch_to_design import sketch_to_design

        result = sketch_to_design(
            sketch=sketch,
            category=category,
            color=_none_if_blank(color),
            fabric=_none_if_blank(fabric),
            style_modifier=_none_if_blank(style_modifier),
            steps=int(steps),
            guidance_scale=float(guidance),
            sketch_scale=float(sketch_scale),
            seed=_parse_seed(seed),
            generator=get_sketch_generator(),
            return_control_maps=True,
        )
        control_maps = result.metadata.get("_control_maps", [])
        return result.images[0], (control_maps[0] if control_maps else None), result.config.prompt
    except Exception as exc:  # noqa: BLE001 — surface to UI, don't crash
        log.exception("Sketch2Design failed")
        return None, None, f"⚠️ {type(exc).__name__}: {exc}"


def stylemixer_handler(
    ref_a, ref_b, blend, category, garment, fabric, steps, guidance, seed,
):
    """StyleMixer: blend two reference images into a new design."""
    if ref_a is None or ref_b is None:
        return None, "⚠️ Please upload both style references."
    try:
        from pipelines.inference.sdxl_generator import GenerationConfig
        from pipelines.retrieval.style_metadata import extract_palette

        palette_a = extract_palette(ref_a, k=5)
        palette_b = extract_palette(ref_b, k=5)
        prompt, negative, merged = build_style_mix_prompt(
            palette_a, palette_b, float(blend), category,
            garment=_none_if_blank(garment), fabric=_none_if_blank(fabric),
        )
        result = get_base_generator().generate(GenerationConfig(
            prompt=prompt, negative_prompt=negative,
            num_inference_steps=int(steps), guidance_scale=float(guidance),
            seed=_parse_seed(seed),
        ))
        info = (
            f"**Reference A palette:** {', '.join(palette_a) or '-'}\n\n"
            f"**Reference B palette:** {', '.join(palette_b) or '-'}\n\n"
            f"**Merged palette (blend={float(blend):.2f}):** {', '.join(merged) or '-'}\n\n"
            f"**Prompt:** {prompt}"
        )
        return result.images[0], info
    except Exception as exc:  # noqa: BLE001
        log.exception("StyleMixer failed")
        return None, f"⚠️ {type(exc).__name__}: {exc}"


def wardrobegen_handler(
    occasion, body_type, preferences, category, k, persist_dir,
):
    """WardrobeGen: occasion + body type + preferences -> RAG recommendations."""
    try:
        query = build_wardrobe_query(occasion, body_type, preferences, category)
        index = get_style_index(persist_dir or DEFAULT_CHROMA)
        results = index.recommend(text=query, k=int(k))

        # Build a gallery from existing image files only.
        gallery = []
        for r in results:
            p = Path(r.get("image_path", ""))
            caption = (f"#{r['rank']} {r.get('category','?')} · "
                       f"{', '.join(r.get('color_palette', [])) or '-'} · "
                       f"{r.get('occasion','-')}")
            if p.exists():
                gallery.append((str(p), caption))
        md = format_recommendations_md(results, body_type=body_type, occasion=occasion)
        if not gallery and results:
            md += "\n\n_(Reference images not found on disk; showing metadata only.)_"
        md = f"**Query:** `{query}`\n\n" + md
        return gallery, md
    except Exception as exc:  # noqa: BLE001
        log.exception("WardrobeGen failed")
        return [], f"⚠️ {type(exc).__name__}: {exc}\n\nIs the Chroma index built at `{persist_dir}`?"
