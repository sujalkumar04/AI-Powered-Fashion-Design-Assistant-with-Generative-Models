"""
Style metadata derivation: color palette + occasion.

- Color palette: k-means dominant colors on an image, mapped to named colors
  with proportions (e.g. ["navy", "white", "gold"]).
- Occasion: heuristic mapping from category / silhouette / texture / caption
  keywords to a wearing occasion (festive, formal, casual, ...).

The named-color logic is pure-numpy and unit-testable; image decoding/k-means
lazily imports OpenCV.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

# (R, G, B) reference points; nearest neighbour in RGB space wins.
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 20), "white": (240, 240, 240), "gray": (128, 128, 128),
    "red": (200, 30, 30), "maroon": (110, 20, 30), "orange": (235, 140, 40),
    "yellow": (235, 220, 60), "gold": (200, 170, 70), "beige": (220, 200, 160),
    "brown": (120, 80, 45), "green": (50, 150, 60), "olive": (110, 120, 50),
    "teal": (40, 130, 130), "blue": (45, 80, 200), "navy": (30, 40, 90),
    "purple": (120, 50, 160), "pink": (235, 150, 185),
}

# Keyword -> occasion. First matching occasion (in this order) wins.
OCCASION_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("bridal", ("bridal", "wedding", "gown with train", "lehenga", "sherwani")),
    ("festive / ethnic", ("saree", "sari", "kurta", "kurti", "anarkali",
                          "ethnic", "embroider", "zari", "traditional", "salwar")),
    ("evening / party", ("evening", "cocktail", "gown", "sequin", "party",
                         "glitter", "ball")),
    ("formal / work", ("suit", "blazer", "formal", "tailored", "office",
                       "business", "trouser", "pencil skirt")),
    ("athletic", ("sport", "active", "legging", "jogger", "track", "gym",
                  "athleisure", "performance")),
    ("beach / resort", ("beach", "resort", "swim", "bikini", "kaftan", "linen")),
    ("casual / everyday", ("tee", "t-shirt", "jeans", "hoodie", "denim",
                           "sweater", "casual", "streetwear", "cargo")),
]
DEFAULT_OCCASION = "casual / everyday"


def nearest_color_name(rgb) -> str:
    """Map an (R, G, B) triple to the nearest named color."""
    import numpy as np

    arr = np.asarray(rgb, dtype=np.float32)
    best, best_dist = "unknown", float("inf")
    for name, ref in NAMED_COLORS.items():
        dist = float(np.sum((arr - np.asarray(ref, dtype=np.float32)) ** 2))
        if dist < best_dist:
            best, best_dist = name, dist
    return best


def extract_palette(
    image: "str | Image",
    bbox: tuple[int, int, int, int] | None = None,
    k: int = 5,
    resize_to: int = 96,
    min_proportion: float = 0.06,
) -> list[str]:
    """
    Return an ordered list of named dominant colors (largest cluster first).

    Clusters smaller than `min_proportion` of pixels are dropped, and duplicate
    color names are merged, so the palette is concise.
    """
    import cv2
    import numpy as np
    from PIL import Image as PILImage

    if isinstance(image, str):
        img = cv2.imread(image)
        if img is None:
            return []
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    else:
        img = np.array(image.convert("RGB"))

    if bbox is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]
    if img.size == 0:
        return []

    scale = resize_to / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pixels = img.reshape(-1, 3).astype(np.float32)

    k_eff = int(min(k, len(np.unique(pixels, axis=0))))
    if k_eff < 1:
        return []
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(pixels, k_eff, None, criteria, 3, cv2.KMEANS_PP_CENTERS)

    counts = np.bincount(labels.flatten(), minlength=k_eff)
    proportions = counts / counts.sum()
    order = np.argsort(proportions)[::-1]

    palette: list[str] = []
    for idx in order:
        if proportions[idx] < min_proportion:
            continue
        name = nearest_color_name(tuple(int(c) for c in centers[idx]))
        if name not in palette:
            palette.append(name)
    return palette


def infer_occasion(
    category: str = "",
    silhouette: str = "",
    texture: str = "",
    caption: str = "",
) -> str:
    """Infer a wearing occasion from available style descriptors."""
    haystack = " ".join([category, silhouette, texture, caption]).lower()
    for occasion, keywords in OCCASION_RULES:
        if any(kw in haystack for kw in keywords):
            return occasion
    return DEFAULT_OCCASION
