"""
Fashion-specific prompt template library for text-to-image generation.

Each garment family (dresses, streetwear, ethnic wear, ...) has a template with
named slots that get filled from user input or sensible defaults. Templates are
composed as:

    <subject>, <details>, <quality suffix>

and paired with a curated negative prompt that suppresses the failure modes
typical of generated apparel (bad anatomy, warped fabric, text artifacts).

Usage
-----
    from pipelines.inference.fashion_prompts import (
        build_prompt, list_categories, QUALITY_SUFFIX, DEFAULT_NEGATIVE,
    )

    prompt, negative = build_prompt(
        "dress",
        garment="A-line cocktail dress",
        fabric="silk satin",
        color="emerald green",
        style="elegant evening wear",
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field

# Appended to every prompt to push toward editorial, on-figure fashion imagery.
QUALITY_SUFFIX: str = (
    "full-body fashion editorial photograph, professional studio lighting, "
    "sharp focus, high detail fabric texture, photorealistic, 8k, vogue style"
)

# Strong default negative prompt tuned for apparel generation.
DEFAULT_NEGATIVE: str = (
    "deformed, disfigured, bad anatomy, extra limbs, extra fingers, "
    "fused fingers, mutated hands, missing limbs, asymmetric body, "
    "blurry, low quality, low resolution, jpeg artifacts, grainy, "
    "watermark, signature, text, logo, "
    "wrinkled fabric defects, warped clothing, floating clothes, "
    "bad proportions, cropped, out of frame, duplicate, ugly"
)


@dataclass(frozen=True)
class FashionTemplate:
    """A prompt template for one garment family."""

    name: str
    description: str
    # `template` uses {slots}: garment, fabric, color, style, setting.
    template: str
    defaults: dict[str, str] = field(default_factory=dict)
    # Extra negatives specific to this category, merged with DEFAULT_NEGATIVE.
    extra_negative: str = ""
    # Free-form style tags a caller can sample from for variety.
    style_modifiers: tuple[str, ...] = ()


# --------------------------------------------------------------------------- #
# Template registry
# --------------------------------------------------------------------------- #
TEMPLATES: dict[str, FashionTemplate] = {
    "dress": FashionTemplate(
        name="dress",
        description="Dresses — cocktail, evening gowns, day dresses.",
        template=(
            "a {color} {garment} made of {fabric}, {style}, worn by a model, "
            "{setting}"
        ),
        defaults={
            "garment": "elegant A-line dress",
            "fabric": "flowing chiffon",
            "color": "blush pink",
            "style": "graceful silhouette, refined tailoring",
            "setting": "minimal studio backdrop",
        },
        style_modifiers=(
            "haute couture",
            "minimalist",
            "romantic floral",
            "geometric color-blocking",
            "vintage 1950s silhouette",
        ),
    ),
    "streetwear": FashionTemplate(
        name="streetwear",
        description="Urban streetwear — hoodies, oversized fits, techwear.",
        template=(
            "a {color} {garment} in {fabric}, {style}, streetwear lookbook, "
            "{setting}"
        ),
        defaults={
            "garment": "oversized hoodie and cargo pants",
            "fabric": "heavyweight cotton fleece",
            "color": "washed charcoal",
            "style": "relaxed layered fit, urban edge",
            "setting": "concrete urban backdrop, overcast daylight",
        },
        extra_negative="formal gown, ballgown, frilly, lace",
        style_modifiers=(
            "techwear utilitarian",
            "Y2K retro",
            "monochrome minimalist",
            "graffiti graphic print",
            "gorpcore outdoor",
        ),
    ),
    "ethnic": FashionTemplate(
        name="ethnic",
        description="Ethnic / traditional wear — saree, lehenga, kurta, etc.",
        template=(
            "a {color} {garment} in {fabric} with {style}, traditional ethnic "
            "wear, intricate detailing, {setting}"
        ),
        defaults={
            "garment": "embroidered lehenga choli",
            "fabric": "silk with zari work",
            "color": "deep maroon and gold",
            "style": "ornate hand embroidery and mirror work",
            "setting": "warm festive backdrop, soft golden lighting",
        },
        extra_negative="western suit, jeans, casual t-shirt",
        style_modifiers=(
            "Banarasi silk",
            "Rajasthani bandhani",
            "Mughal-inspired embroidery",
            "contemporary indo-western fusion",
            "South Indian temple jewelry styling",
        ),
    ),
    "formal": FashionTemplate(
        name="formal",
        description="Formal / business wear — suits, blazers, tailored sets.",
        template=(
            "a {color} {garment} in {fabric}, {style}, sharp tailoring, "
            "{setting}"
        ),
        defaults={
            "garment": "tailored two-piece suit",
            "fabric": "fine wool",
            "color": "navy blue",
            "style": "crisp business silhouette, structured shoulders",
            "setting": "clean editorial studio, soft key light",
        },
        style_modifiers=(
            "power-dressing",
            "double-breasted",
            "monochrome tonal",
            "pinstripe heritage",
        ),
    ),
    "bridal": FashionTemplate(
        name="bridal",
        description="Bridal couture — wedding gowns and bridal ensembles.",
        template=(
            "a {color} {garment} in {fabric}, {style}, bridal couture, "
            "luxurious detailing, {setting}"
        ),
        defaults={
            "garment": "flowing wedding gown with train",
            "fabric": "lace and tulle",
            "color": "ivory white",
            "style": "delicate beadwork, romantic silhouette",
            "setting": "soft dreamy lighting, elegant backdrop",
        },
        style_modifiers=(
            "ball gown",
            "mermaid silhouette",
            "boho lace",
            "regal cathedral train",
        ),
    ),
    "activewear": FashionTemplate(
        name="activewear",
        description="Athleisure / sportswear — leggings, sets, performance.",
        template=(
            "a {color} {garment} in {fabric}, {style}, athletic fit, "
            "{setting}"
        ),
        defaults={
            "garment": "matching sports bra and leggings set",
            "fabric": "moisture-wicking performance knit",
            "color": "slate teal",
            "style": "sleek aerodynamic seams, active silhouette",
            "setting": "bright clean studio, dynamic pose",
        },
        extra_negative="gown, suit, heavy embroidery",
        style_modifiers=(
            "seamless compression",
            "color-block panels",
            "retro 80s aerobics",
            "minimalist monochrome",
        ),
    ),
    "outerwear": FashionTemplate(
        name="outerwear",
        description="Coats, jackets, trench, puffers.",
        template=(
            "a {color} {garment} in {fabric}, {style}, {setting}"
        ),
        defaults={
            "garment": "longline trench coat",
            "fabric": "water-resistant gabardine",
            "color": "camel tan",
            "style": "structured drape, belted waist",
            "setting": "autumn street setting, natural light",
        },
        style_modifiers=(
            "oversized puffer",
            "tailored wool overcoat",
            "cropped biker jacket",
            "quilted heritage",
        ),
    ),
}


# --------------------------------------------------------------------------- #
# Public helpers
# --------------------------------------------------------------------------- #
def list_categories() -> list[str]:
    """Return the available template category keys."""
    return sorted(TEMPLATES)


def get_template(category: str) -> FashionTemplate:
    """Look up a template, raising a helpful error if it's unknown."""
    key = category.strip().lower()
    if key not in TEMPLATES:
        raise KeyError(
            f"Unknown fashion category {category!r}. "
            f"Available: {', '.join(list_categories())}"
        )
    return TEMPLATES[key]


def build_prompt(
    category: str,
    *,
    style_modifier: str | None = None,
    add_quality_suffix: bool = True,
    **slots: str,
) -> tuple[str, str]:
    """
    Build a (positive_prompt, negative_prompt) pair for a fashion category.

    Any unspecified slot falls back to the template's default. Unknown slot
    names are ignored so callers can pass loose metadata safely.

    Parameters
    ----------
    category
        One of `list_categories()` (e.g. "dress", "streetwear", "ethnic").
    style_modifier
        Optional extra style tag appended to the subject (free text).
    add_quality_suffix
        Append the shared editorial QUALITY_SUFFIX.
    **slots
        Overrides for template slots: garment, fabric, color, style, setting.
    """
    tpl = get_template(category)

    fills = dict(tpl.defaults)
    for key, value in slots.items():
        if value:  # ignore empty / None overrides
            fills[key] = value

    # Fill the template; missing slots default to empty rather than KeyError.
    try:
        subject = tpl.template.format(**fills)
    except KeyError:
        # Permissive fallback for templates referencing a slot with no default.
        from string import Formatter

        safe = {
            name: fills.get(name, "")
            for _, name, _, _ in Formatter().parse(tpl.template)
            if name
        }
        subject = tpl.template.format(**safe)

    parts = [subject]
    if style_modifier:
        parts.append(style_modifier)
    if add_quality_suffix:
        parts.append(QUALITY_SUFFIX)
    positive = ", ".join(p.strip(", ") for p in parts if p.strip())

    negative = DEFAULT_NEGATIVE
    if tpl.extra_negative:
        negative = f"{DEFAULT_NEGATIVE}, {tpl.extra_negative}"

    return positive, negative
