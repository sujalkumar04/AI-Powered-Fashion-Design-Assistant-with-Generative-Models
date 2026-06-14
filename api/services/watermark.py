"""Image watermarking (visible, semi-transparent label)."""

from __future__ import annotations

import logging

log = logging.getLogger("watermark")


def _load_font(size: int):
    from PIL import ImageFont

    for name in ("DejaVuSans.ttf", "Arial.ttf", "arial.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    return ImageFont.load_default()


def add_watermark(image, text: str = "AI Generated", opacity: int = 160):
    """
    Overlay a translucent text watermark in the bottom-right corner.

    Returns a new RGB PIL image; input is not mutated.
    """
    from PIL import Image, ImageDraw

    base = image.convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    font_size = max(14, base.width // 32)
    font = _load_font(font_size)

    # measure text
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    pad = max(4, base.width // 120)

    x1 = base.width - tw - 3 * pad
    y1 = base.height - th - 3 * pad
    # backing plate for legibility
    draw.rectangle(
        [x1 - pad, y1 - pad, base.width - pad, base.height - pad],
        fill=(0, 0, 0, 90),
    )
    draw.text((x1, y1), text, font=font, fill=(255, 255, 255, opacity))

    return Image.alpha_composite(base, overlay).convert("RGB")
