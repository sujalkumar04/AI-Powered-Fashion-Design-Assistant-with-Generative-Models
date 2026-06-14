"""
Unit tests for the dependency-light logic across the project.

These cover the pure-python paths (prompt building, metadata derivation, style
registry, API safety helpers) that don't require torch / diffusers / a GPU, so
they run fast in CI. Heavy generation paths are intentionally not exercised here.
"""

from __future__ import annotations

import pytest


# --------------------------------------------------------------------------- #
# Fashion prompt library
# --------------------------------------------------------------------------- #
def test_list_categories_nonempty():
    from pipelines.inference.fashion_prompts import list_categories

    cats = list_categories()
    assert "dress" in cats and "ethnic" in cats and "streetwear" in cats
    assert len(cats) >= 7


def test_build_prompt_merges_overrides_and_negatives():
    from pipelines.inference.fashion_prompts import build_prompt

    pos, neg = build_prompt("dress", color="emerald green", fabric="silk satin")
    assert "emerald green" in pos
    assert "silk satin" in pos
    assert "vogue style" in pos          # quality suffix appended
    assert "deformed" in neg             # default negative present


def test_build_prompt_extra_negative_for_streetwear():
    from pipelines.inference.fashion_prompts import build_prompt

    _, neg = build_prompt("streetwear")
    assert "gown" in neg                 # category-specific extra negative


def test_build_prompt_unknown_category_raises():
    from pipelines.inference.fashion_prompts import build_prompt

    with pytest.raises(KeyError):
        build_prompt("spacesuit")


# --------------------------------------------------------------------------- #
# Style metadata
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("rgb,expected", [
    ((30, 40, 90), "navy"),
    ((235, 150, 185), "pink"),
    ((20, 20, 20), "black"),
])
def test_nearest_color_name(rgb, expected):
    from pipelines.retrieval.style_metadata import nearest_color_name

    assert nearest_color_name(rgb) == expected


@pytest.mark.parametrize("category,expected", [
    ("Lehenga", "bridal"),
    ("Blazer", "formal / work"),
    ("Leggings", "athletic"),
])
def test_infer_occasion(category, expected):
    from pipelines.retrieval.style_metadata import infer_occasion

    assert infer_occasion(category) == expected


# --------------------------------------------------------------------------- #
# Style manifest registry
# --------------------------------------------------------------------------- #
def test_style_manifest_roundtrip(tmp_path):
    from models.registry.style_manifest import StyleEntry, add_style, get_style, list_styles

    manifest = tmp_path / "styles.json"
    add_style(StyleEntry("acme", "<acme-style>", "models/checkpoints/acme",
                         "sdxl-base", rank=16), manifest)
    add_style(StyleEntry("lux", "<lux-style>", "models/checkpoints/lux",
                         "sdxl-base", rank=32, weight=0.9), manifest)

    names = {e.name for e in list_styles(manifest)}
    assert names == {"acme", "lux"}
    lux = get_style("lux", manifest)
    assert lux.rank == 32 and lux.trigger_token == "<lux-style>"
    assert get_style("missing", manifest) is None


# --------------------------------------------------------------------------- #
# API safety helpers
# --------------------------------------------------------------------------- #
def test_nsfw_prompt_blocklist():
    from api.services.nsfw import check_prompt

    assert check_prompt("an elegant emerald evening gown") == []
    flagged = check_prompt("a nude explicit photo")
    assert "nude" in flagged and "explicit" in flagged


def test_wardrobe_query_injects_body_type():
    from app.services import build_wardrobe_query

    q = build_wardrobe_query("summer wedding", "Pear / Triangle", "pastel colors", "dress")
    assert "dress" in q
    assert "summer wedding" in q
    assert "A-line" in q                 # body-type silhouette advice
    assert "pastel colors" in q


def test_merge_palettes_blend_extremes():
    from app.services import merge_palettes

    a, b = ["navy", "white", "gold"], ["red", "black"]
    # blend 0 -> A colors lead; blend 1 -> B colors lead
    assert merge_palettes(a, b, 0.0)[0] == "navy"
    assert merge_palettes(a, b, 1.0)[0] == "red"
    assert len(merge_palettes(a, b, 0.5)) <= 6
