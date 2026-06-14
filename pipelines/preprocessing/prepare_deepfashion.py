"""
Download, organize, validate, and extract structured metadata from the
DeepFashion *Category and Attribute Prediction* benchmark.

The script produces a single tidy CSV with one row per image and the columns:

    image_path, category, category_type, silhouette, texture, color,
    partition, x1, y1, x2, y2, width, height, valid, issues

Field sources
-------------
- category / category_type : list_category_img.txt + list_category_cloth.txt
- texture                  : attributes of type 1 in list_attr_cloth.txt
- silhouette               : attributes of type 3 (shape) in list_attr_cloth.txt
- color                    : DERIVED at preprocessing time (dominant-color
                             k-means on the bbox crop) — DeepFashion has no
                             color annotation.
- partition                : list_eval_partition.txt (train / val / test)

DeepFashion access
------------------
DeepFashion is distributed by CUHK via Google Drive behind a consent form,
so there is no stable public direct-download URL. Two ways to get the data:

  1. Request access (https://mmlab.ie.cuhk.edu.hk/projects/DeepFashion.html),
     download the "Category and Attribute Prediction Benchmark" archives, and
     unzip them under --root so the layout is:

        <root>/
          Anno_coarse/ (or Anno/)
            list_category_cloth.txt
            list_category_img.txt
            list_attr_cloth.txt
            list_attr_img.txt
            list_bbox.txt
          Eval/
            list_eval_partition.txt
          img/
            <category folders>/<image>.jpg

  2. If you have the Google Drive file IDs, pass them to the `download`
     subcommand and it will fetch + unzip them with `gdown`.

Usage
-----
    # End-to-end build (assumes data already unzipped under ./data/raw/deepfashion)
    python -m pipelines.preprocessing.prepare_deepfashion build \
        --root data/raw/deepfashion \
        --out  data/processed/deepfashion_metadata.csv \
        --extract-color

    # Validate only / sample a subset
    python -m pipelines.preprocessing.prepare_deepfashion build \
        --root data/raw/deepfashion --out /tmp/sample.csv --limit 2000

    # Download via gdown (needs file IDs you obtained after consenting)
    python -m pipelines.preprocessing.prepare_deepfashion download \
        --root data/raw/deepfashion --file-id <DRIVE_ID> --name img.zip
"""

from __future__ import annotations

import argparse
import logging
import sys
import zipfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import pandas as pd

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("deepfashion")

# DeepFashion attribute types (from list_attr_cloth.txt header docs).
ATTR_TEXTURE = 1
ATTR_FABRIC = 2
ATTR_SHAPE = 3  # used as "silhouette"
ATTR_PART = 4
ATTR_STYLE = 5

# DeepFashion category types (from list_category_cloth.txt docs).
CATEGORY_TYPE = {1: "upper-body", 2: "lower-body", 3: "full-body"}

# Minimal named-color palette for mapping dominant RGB -> human-readable color.
# (R, G, B) reference points; nearest neighbour in RGB space wins.
NAMED_COLORS: dict[str, tuple[int, int, int]] = {
    "black": (20, 20, 20),
    "white": (240, 240, 240),
    "gray": (128, 128, 128),
    "red": (200, 30, 30),
    "maroon": (110, 20, 30),
    "orange": (235, 140, 40),
    "yellow": (235, 220, 60),
    "beige": (220, 200, 160),
    "brown": (120, 80, 45),
    "green": (50, 150, 60),
    "olive": (110, 120, 50),
    "teal": (40, 130, 130),
    "blue": (45, 80, 200),
    "navy": (30, 40, 90),
    "purple": (120, 50, 160),
    "pink": (235, 150, 185),
}


# --------------------------------------------------------------------------- #
# Download
# --------------------------------------------------------------------------- #
def download_drive(file_id: str, dest: Path) -> None:
    """Download a single Google Drive file by ID using gdown."""
    try:
        import gdown  # noqa: WPS433 (lazy import — optional dependency)
    except ImportError as exc:  # pragma: no cover
        raise SystemExit(
            "gdown is required for the `download` command. Install with: pip install gdown"
        ) from exc

    dest.parent.mkdir(parents=True, exist_ok=True)
    log.info("Downloading Drive file %s -> %s", file_id, dest)
    gdown.download(id=file_id, output=str(dest), quiet=False)


def maybe_unzip(archive: Path, root: Path) -> None:
    """Unzip *archive* into *root* if it is a .zip."""
    if archive.suffix.lower() != ".zip":
        return
    log.info("Extracting %s -> %s", archive.name, root)
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(root)


# --------------------------------------------------------------------------- #
# Annotation parsing
# --------------------------------------------------------------------------- #
def _find_anno_dir(root: Path) -> Path:
    """Return the annotation directory (Anno_coarse preferred, then Anno)."""
    for name in ("Anno_coarse", "Anno", "anno"):
        candidate = root / name
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(
        f"No annotation folder (Anno_coarse/Anno) found under {root}. "
        "Make sure the DeepFashion archives are unzipped there."
    )


def _read_listfile(path: Path) -> Iterator[list[str]]:
    """
    Yield tokenized data rows from a DeepFashion list file.

    These files start with a line containing the row count, then a header
    line, then the data rows. We skip the first two lines and split on
    runs of whitespace (image paths never contain spaces).
    """
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        lines = fh.read().splitlines()
    if len(lines) < 2:
        raise ValueError(f"{path} looks empty / malformed.")
    for line in lines[2:]:
        line = line.strip()
        if line:
            yield line.split()


def parse_categories(anno: Path) -> tuple[list[str], list[int]]:
    """Return (category_names, category_types) indexed 0-based."""
    names: list[str] = []
    types: list[int] = []
    for tok in _read_listfile(anno / "list_category_cloth.txt"):
        # name may contain trailing tokens only if it had spaces (it won't);
        # last token is the type, the rest is the name.
        types.append(int(tok[-1]))
        names.append(" ".join(tok[:-1]))
    log.info("Parsed %d clothing categories.", len(names))
    return names, types


def parse_attribute_defs(anno: Path) -> tuple[list[str], list[int]]:
    """Return (attribute_names, attribute_types) indexed 0-based (len ~1000)."""
    names: list[str] = []
    types: list[int] = []
    for tok in _read_listfile(anno / "list_attr_cloth.txt"):
        types.append(int(tok[-1]))
        names.append(" ".join(tok[:-1]))
    log.info("Parsed %d attribute definitions.", len(names))
    return names, types


def parse_img_categories(anno: Path) -> dict[str, int]:
    """Map image_path -> 1-based category label."""
    mapping: dict[str, int] = {}
    for tok in _read_listfile(anno / "list_category_img.txt"):
        mapping[tok[0]] = int(tok[1])
    log.info("Parsed category labels for %d images.", len(mapping))
    return mapping


def parse_bboxes(anno: Path) -> dict[str, tuple[int, int, int, int]]:
    """Map image_path -> (x1, y1, x2, y2)."""
    mapping: dict[str, tuple[int, int, int, int]] = {}
    bbox_path = anno / "list_bbox.txt"
    if not bbox_path.exists():
        log.warning("list_bbox.txt not found — bbox columns will be empty.")
        return mapping
    for tok in _read_listfile(bbox_path):
        mapping[tok[0]] = (int(tok[1]), int(tok[2]), int(tok[3]), int(tok[4]))
    log.info("Parsed bounding boxes for %d images.", len(mapping))
    return mapping


def parse_partitions(root: Path) -> dict[str, str]:
    """Map image_path -> 'train' | 'val' | 'test'."""
    path = root / "Eval" / "list_eval_partition.txt"
    mapping: dict[str, str] = {}
    if not path.exists():
        log.warning("Eval/list_eval_partition.txt not found — partition empty.")
        return mapping
    for tok in _read_listfile(path):
        mapping[tok[0]] = tok[1]
    log.info("Parsed partitions for %d images.", len(mapping))
    return mapping


def parse_img_attributes(
    anno: Path,
    keep_idx: list[int],
) -> Iterator[tuple[str, np.ndarray]]:
    """
    Stream (image_path, values_for_kept_attributes) from list_attr_img.txt.

    Only the columns in *keep_idx* are retained to keep memory bounded — the
    raw matrix is ~289k x 1000.
    """
    path = anno / "list_attr_img.txt"
    keep = np.asarray(keep_idx, dtype=np.int64)
    with path.open("r", encoding="utf-8", errors="replace") as fh:
        # skip count + header
        fh.readline()
        fh.readline()
        for line in fh:
            parts = line.split()
            if not parts:
                continue
            img = parts[0]
            vals = np.asarray(parts[1:], dtype=np.int8)  # values in {-1, 0, 1}
            yield img, vals[keep]


# --------------------------------------------------------------------------- #
# Color extraction (preprocessing)
# --------------------------------------------------------------------------- #
def _nearest_color_name(rgb: tuple[int, int, int]) -> str:
    """Map an RGB triple to the nearest named color."""
    arr = np.asarray(rgb, dtype=np.float32)
    best, best_dist = "unknown", float("inf")
    for name, ref in NAMED_COLORS.items():
        dist = float(np.sum((arr - np.asarray(ref, dtype=np.float32)) ** 2))
        if dist < best_dist:
            best, best_dist = name, dist
    return best


def dominant_color(
    image_path: Path,
    bbox: tuple[int, int, int, int] | None,
    k: int = 3,
    resize_to: int = 64,
) -> str | None:
    """
    Return the nearest named color of the dominant cluster in the (cropped)
    image, or None if the image cannot be processed.
    """
    try:
        import cv2  # lazy import — heavy, only needed with --extract-color
    except ImportError as exc:  # pragma: no cover
        raise SystemExit("opencv-python is required for --extract-color") from exc

    img = cv2.imread(str(image_path))
    if img is None:
        return None
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    if bbox is not None:
        h, w = img.shape[:2]
        x1, y1, x2, y2 = bbox
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)
        if x2 > x1 and y2 > y1:
            img = img[y1:y2, x1:x2]

    if img.size == 0:
        return None

    # Downscale for speed, then k-means the pixels.
    scale = resize_to / max(img.shape[:2])
    if scale < 1:
        img = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    pixels = img.reshape(-1, 3).astype(np.float32)

    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    k_eff = int(min(k, len(np.unique(pixels, axis=0))))
    if k_eff < 1:
        return None
    _, labels, centers = cv2.kmeans(
        pixels, k_eff, None, criteria, 3, cv2.KMEANS_PP_CENTERS
    )
    counts = np.bincount(labels.flatten())
    dominant = centers[int(np.argmax(counts))]
    return _nearest_color_name(tuple(int(c) for c in dominant))


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
@dataclass
class Stats:
    """Accumulated validation counters for the run summary."""

    total: int = 0
    missing_file: int = 0
    unreadable: int = 0
    bad_bbox: int = 0
    missing_category: int = 0
    no_partition: int = 0
    valid: int = 0
    issue_examples: list[str] = field(default_factory=list)

    def record(self, issues: list[str]) -> None:
        self.total += 1
        if not issues:
            self.valid += 1
        elif len(self.issue_examples) < 10:
            self.issue_examples.append("; ".join(issues))

    def summary(self) -> str:
        return (
            f"\n{'='*52}\n"
            f" Validation summary\n{'-'*52}\n"
            f"  total rows        : {self.total}\n"
            f"  valid             : {self.valid}\n"
            f"  missing file      : {self.missing_file}\n"
            f"  unreadable image  : {self.unreadable}\n"
            f"  invalid bbox      : {self.bad_bbox}\n"
            f"  missing category  : {self.missing_category}\n"
            f"  no partition      : {self.no_partition}\n"
            f"{'='*52}"
        )


def validate_image(
    image_path: Path,
    bbox: tuple[int, int, int, int] | None,
    check_readable: bool,
    stats: Stats,
) -> tuple[bool, list[str], int | None, int | None]:
    """
    Validate one image. Returns (ok, issues, width, height).

    `check_readable=False` skips opening the file (fast path for big runs).
    """
    issues: list[str] = []
    width = height = None

    if not image_path.exists():
        issues.append("missing_file")
        stats.missing_file += 1
        return False, issues, width, height

    if check_readable:
        try:
            from PIL import Image  # lazy import

            with Image.open(image_path) as im:
                im.verify()
            with Image.open(image_path) as im:
                width, height = im.size
        except Exception as exc:  # noqa: BLE001 — any decode error is a failure
            issues.append(f"unreadable:{type(exc).__name__}")
            stats.unreadable += 1
            return False, issues, width, height

    if bbox is not None:
        x1, y1, x2, y2 = bbox
        if x2 <= x1 or y2 <= y1 or x1 < 0 or y1 < 0:
            issues.append("invalid_bbox")
            stats.bad_bbox += 1
        elif width and height and (x2 > width or y2 > height):
            issues.append("bbox_out_of_bounds")
            stats.bad_bbox += 1

    return len(issues) == 0, issues, width, height


# --------------------------------------------------------------------------- #
# Build pipeline
# --------------------------------------------------------------------------- #
def _join_present(values: np.ndarray, names: list[str]) -> str:
    """Return a comma-joined list of attribute names where value == 1."""
    present = [names[i] for i, v in enumerate(values) if v == 1]
    return ",".join(present)


def build(
    root: Path,
    out_csv: Path,
    limit: int | None,
    extract_color: bool,
    validate_readable: bool,
) -> None:
    anno = _find_anno_dir(root)

    cat_names, cat_types = parse_categories(anno)
    attr_names, attr_types = parse_attribute_defs(anno)

    texture_idx = [i for i, t in enumerate(attr_types) if t == ATTR_TEXTURE]
    shape_idx = [i for i, t in enumerate(attr_types) if t == ATTR_SHAPE]
    keep_idx = texture_idx + shape_idx
    texture_names = [attr_names[i] for i in texture_idx]
    shape_names = [attr_names[i] for i in shape_idx]
    log.info(
        "Tracking %d texture + %d silhouette(shape) attributes.",
        len(texture_idx),
        len(shape_idx),
    )

    img_cat = parse_img_categories(anno)
    bboxes = parse_bboxes(anno)
    partitions = parse_partitions(root)

    stats = Stats()
    color_cache: dict[str, str] = {}
    rows: list[dict] = []

    for n, (img_rel, values) in enumerate(parse_img_attributes(anno, keep_idx)):
        if limit is not None and n >= limit:
            break

        image_path = root / img_rel
        bbox = bboxes.get(img_rel)

        # --- category ---
        cat_label = img_cat.get(img_rel)
        if cat_label is None or not (1 <= cat_label <= len(cat_names)):
            category = ""
            category_type = ""
            stats.missing_category += 1
            issues_cat = ["missing_category"]
        else:
            category = cat_names[cat_label - 1]
            category_type = CATEGORY_TYPE.get(cat_types[cat_label - 1], "unknown")
            issues_cat = []

        # --- texture / silhouette ---
        tex_vals = values[: len(texture_idx)]
        shape_vals = values[len(texture_idx) :]
        texture = _join_present(tex_vals, texture_names)
        silhouette = _join_present(shape_vals, shape_names)

        # --- partition ---
        partition = partitions.get(img_rel, "")
        if not partition:
            stats.no_partition += 1

        # --- validation ---
        ok, issues, width, height = validate_image(
            image_path, bbox, validate_readable, stats
        )
        issues = issues_cat + issues

        # --- color (optional, only for otherwise-valid images) ---
        color = ""
        if extract_color and ok:
            if img_rel in color_cache:
                color = color_cache[img_rel]
            else:
                color = dominant_color(image_path, bbox) or ""
                color_cache[img_rel] = color

        stats.record(issues)

        x1, y1, x2, y2 = bbox if bbox else ("", "", "", "")
        rows.append(
            {
                "image_path": img_rel,
                "category": category,
                "category_type": category_type,
                "silhouette": silhouette,
                "texture": texture,
                "color": color,
                "partition": partition,
                "x1": x1,
                "y1": y1,
                "x2": x2,
                "y2": y2,
                "width": width if width is not None else "",
                "height": height if height is not None else "",
                "valid": ok and not issues_cat,
                "issues": "|".join(issues),
            }
        )

        if (n + 1) % 20000 == 0:
            log.info("Processed %d images...", n + 1)

    df = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)
    log.info("Wrote %d rows -> %s", len(df), out_csv)

    # Quick distributions for sanity.
    if not df.empty:
        top_cats = Counter(df["category"]).most_common(5)
        log.info("Top categories: %s", top_cats)
        if extract_color:
            top_colors = Counter(c for c in df["color"] if c).most_common(5)
            log.info("Top colors: %s", top_colors)
    log.info(stats.summary())


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_build(args: argparse.Namespace) -> None:
    build(
        root=Path(args.root),
        out_csv=Path(args.out),
        limit=args.limit,
        extract_color=args.extract_color,
        validate_readable=not args.no_validate_images,
    )


def _cmd_download(args: argparse.Namespace) -> None:
    root = Path(args.root)
    dest = root / args.name
    download_drive(args.file_id, dest)
    if not args.no_unzip:
        maybe_unzip(dest, root)


def main(argv: Iterable[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Prepare the DeepFashion Category & Attribute benchmark."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Parse annotations -> structured CSV.")
    p_build.add_argument("--root", required=True, help="DeepFashion root dir.")
    p_build.add_argument("--out", required=True, help="Output CSV path.")
    p_build.add_argument("--limit", type=int, default=None, help="Max images.")
    p_build.add_argument(
        "--extract-color",
        action="store_true",
        help="Derive a named dominant color per image (slow; needs opencv).",
    )
    p_build.add_argument(
        "--no-validate-images",
        action="store_true",
        help="Skip opening images (faster; only checks existence + bbox math).",
    )
    p_build.set_defaults(func=_cmd_build)

    p_dl = sub.add_parser("download", help="Fetch a Drive file via gdown.")
    p_dl.add_argument("--root", required=True, help="Destination root dir.")
    p_dl.add_argument("--file-id", required=True, help="Google Drive file ID.")
    p_dl.add_argument("--name", required=True, help="Saved filename (e.g. img.zip).")
    p_dl.add_argument("--no-unzip", action="store_true", help="Do not unzip.")
    p_dl.set_defaults(func=_cmd_download)

    args = parser.parse_args(list(argv) if argv is not None else None)
    args.func(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
