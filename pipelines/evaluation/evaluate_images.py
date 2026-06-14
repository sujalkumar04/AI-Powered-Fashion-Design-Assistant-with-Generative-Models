"""
Evaluate generated fashion images against a reference set.

Computes two complementary quality metrics and writes a JSON + console report:

  * FID  (Frechet Inception Distance) — distributional realism of the generated
    set vs. the reference set, using InceptionV3 features (via torchmetrics).
    Lower is better.

  * CLIP score — semantic quality, in one of two modes:
      - image-to-image (default): mean CLIP cosine similarity between each
        generated image and the reference set (similarity to the closest
        reference and to the reference centroid). Higher is better.
      - text-to-image (if --captions given): standard CLIPScore measuring how
        well each generated image matches its prompt. Higher (0-100) is better.

Inputs
------
  --generated   folder of generated images
  --reference   folder of reference / ground-truth images
  --captions    (optional) JSON {filename: prompt} or a directory of <name>.txt
                files, enabling the text-to-image CLIPScore.

Output
------
  A quality report printed to stdout and written to --out (JSON), including
  per-image CLIP scores when a CSV path is supplied via --per-image-csv.

Usage
-----
    python -m pipelines.evaluation.evaluate_images \
        --generated data/processed/outputs \
        --reference data/raw/deepfashion/img \
        --out reports/eval_report.json

Notes
-----
FID is biased and high-variance for small sample sizes; aim for >= 2000 images
per set. The script warns when either set is small.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("evaluate")

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tiff"}
FID_MIN_RECOMMENDED = 2000
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"


# --------------------------------------------------------------------------- #
# Report containers
# --------------------------------------------------------------------------- #
@dataclass
class EvalReport:
    """Structured evaluation result."""

    num_generated: int
    num_reference: int
    device: str
    fid: float | None = None
    fid_feature_dim: int = 2048
    clip_mode: str = "image-to-image"
    clip_model: str = f"{CLIP_MODEL}/{CLIP_PRETRAINED}"
    # image-to-image metrics
    clip_sim_to_centroid: float | None = None
    clip_sim_to_nearest: float | None = None
    # text-to-image metric
    clip_text_score: float | None = None
    warnings: list[str] = field(default_factory=list)

    def to_json(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    def summary(self) -> str:
        lines = [
            "",
            "=" * 56,
            " Fashion image quality report",
            "-" * 56,
            f"  generated images : {self.num_generated}",
            f"  reference images : {self.num_reference}",
            f"  device           : {self.device}",
            "-" * 56,
        ]
        if self.fid is not None:
            lines.append(f"  FID (lower=better)            : {self.fid:.3f}")
        if self.clip_mode == "image-to-image":
            if self.clip_sim_to_centroid is not None:
                lines.append(
                    f"  CLIP sim -> ref centroid      : {self.clip_sim_to_centroid:.4f}"
                )
            if self.clip_sim_to_nearest is not None:
                lines.append(
                    f"  CLIP sim -> nearest ref       : {self.clip_sim_to_nearest:.4f}"
                )
        else:
            if self.clip_text_score is not None:
                lines.append(
                    f"  CLIPScore (text alignment)    : {self.clip_text_score:.2f}"
                )
        if self.warnings:
            lines.append("-" * 56)
            for w in self.warnings:
                lines.append(f"  [warn] {w}")
        lines.append("=" * 56)
        return "\n".join(lines)


# --------------------------------------------------------------------------- #
# IO helpers
# --------------------------------------------------------------------------- #
def list_images(folder: Path) -> list[Path]:
    """Return sorted image file paths under *folder* (recursive)."""
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a directory: {folder}")
    paths = sorted(
        p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS and p.is_file()
    )
    if not paths:
        raise FileNotFoundError(f"No images found under {folder}")
    return paths


def load_captions(spec: Path, image_paths: list[Path]) -> dict[str, str]:
    """
    Load per-image captions.

    Accepts either a JSON mapping {filename: caption} or a directory containing
    <image_stem>.txt sidecar files.
    """
    captions: dict[str, str] = {}
    if spec.is_file() and spec.suffix.lower() == ".json":
        raw = json.loads(spec.read_text(encoding="utf-8"))
        # Keys may be full filenames or bare stems; resolve both against the
        # actual image filenames so either form matches by p.name later.
        by_stem = {p.stem: p.name for p in image_paths}
        by_name = {p.name: p.name for p in image_paths}
        for key, value in raw.items():
            name = by_name.get(key) or by_stem.get(Path(key).stem)
            if name:
                captions[name] = value
            else:
                captions[Path(key).name] = value  # keep unmatched as-is
    elif spec.is_dir():
        for img in image_paths:
            txt = spec / f"{img.stem}.txt"
            if txt.exists():
                captions[img.name] = txt.read_text(encoding="utf-8").strip()
    else:
        raise ValueError(f"--captions must be a .json file or a directory: {spec}")
    return captions


def _safe_load_rgb(path: Path):
    """Open an image as RGB, returning None if it cannot be decoded."""
    from PIL import Image

    try:
        with Image.open(path) as im:
            return im.convert("RGB")
    except Exception as exc:  # noqa: BLE001
        log.warning("Skipping unreadable image %s (%s)", path, type(exc).__name__)
        return None


# --------------------------------------------------------------------------- #
# FID
# --------------------------------------------------------------------------- #
def compute_fid(
    gen_paths: list[Path],
    ref_paths: list[Path],
    device: str,
    batch_size: int,
    feature_dim: int,
) -> float:
    """Compute FID between generated and reference image sets."""
    import torch
    import torchvision.transforms.functional as TF
    from torchmetrics.image.fid import FrechetInceptionDistance

    fid = FrechetInceptionDistance(feature=feature_dim, normalize=False).to(device)

    def to_uint8_batch(paths: list[Path]) -> "torch.Tensor":
        tensors = []
        for p in paths:
            img = _safe_load_rgb(p)
            if img is None:
                continue
            # InceptionV3 input is 299x299; uint8 in [0,255].
            t = TF.pil_to_tensor(img.resize((299, 299)))  # uint8 CxHxW
            tensors.append(t)
        if not tensors:
            return torch.empty(0)
        return torch.stack(tensors).to(device)

    def feed(paths: list[Path], *, real: bool) -> None:
        for i in range(0, len(paths), batch_size):
            batch = to_uint8_batch(paths[i : i + batch_size])
            if batch.numel() == 0:
                continue
            fid.update(batch, real=real)
            log.info(
                "FID %s: %d/%d", "reference" if real else "generated",
                min(i + batch_size, len(paths)), len(paths),
            )

    feed(ref_paths, real=True)
    feed(gen_paths, real=False)
    return float(fid.compute().item())


# --------------------------------------------------------------------------- #
# CLIP
# --------------------------------------------------------------------------- #
def _load_clip(device: str):
    """Load an open_clip model + preprocess + tokenizer."""
    import open_clip

    model, _, preprocess = open_clip.create_model_and_transforms(
        CLIP_MODEL, pretrained=CLIP_PRETRAINED
    )
    model = model.eval().to(device)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL)
    return model, preprocess, tokenizer


def _encode_images(model, preprocess, paths: list[Path], device: str, batch_size: int):
    """Return L2-normalized CLIP image embeddings (N x D) and kept paths."""
    import torch

    feats: list["torch.Tensor"] = []
    kept: list[Path] = []
    buffer = []
    for p in paths:
        img = _safe_load_rgb(p)
        if img is None:
            continue
        buffer.append(preprocess(img))
        kept.append(p)
        if len(buffer) == batch_size:
            feats.append(_encode_flush(model, buffer, device))
            buffer = []
    if buffer:
        feats.append(_encode_flush(model, buffer, device))
    if not feats:
        raise RuntimeError("No images could be encoded by CLIP.")
    embeddings = torch.cat(feats, dim=0)
    return embeddings, kept


def _encode_flush(model, buffer, device):
    import torch

    with torch.no_grad():
        batch = torch.stack(buffer).to(device)
        emb = model.encode_image(batch).float()
        emb = emb / emb.norm(dim=-1, keepdim=True)
    return emb.cpu()


def compute_clip_image_to_image(
    gen_paths: list[Path],
    ref_paths: list[Path],
    device: str,
    batch_size: int,
) -> tuple[float, float, list[tuple[str, float, float]]]:
    """
    Image-to-image CLIP similarity.

    Returns (mean_sim_to_centroid, mean_sim_to_nearest, per_image_rows).
    """
    import torch

    model, preprocess, _ = _load_clip(device)
    gen_emb, gen_kept = _encode_images(model, preprocess, gen_paths, device, batch_size)
    ref_emb, _ = _encode_images(model, preprocess, ref_paths, device, batch_size)

    # Reference centroid (re-normalized).
    centroid = ref_emb.mean(dim=0, keepdim=True)
    centroid = centroid / centroid.norm(dim=-1, keepdim=True)

    sim_centroid = (gen_emb @ centroid.T).squeeze(1)  # N
    sim_matrix = gen_emb @ ref_emb.T  # N x M
    sim_nearest = sim_matrix.max(dim=1).values  # N

    rows = [
        (gen_kept[i].name, float(sim_centroid[i]), float(sim_nearest[i]))
        for i in range(len(gen_kept))
    ]
    return float(sim_centroid.mean()), float(sim_nearest.mean()), rows


def compute_clip_text_to_image(
    gen_paths: list[Path],
    captions: dict[str, str],
    device: str,
    batch_size: int,
) -> tuple[float, list[tuple[str, float, float]]]:
    """
    Text-to-image CLIPScore: 100 * max(cos(img, text), 0), averaged.

    Returns (mean_score, per_image_rows) where rows are (name, score, score).
    """
    import torch

    model, preprocess, tokenizer = _load_clip(device)

    matched = [(p, captions[p.name]) for p in gen_paths if p.name in captions]
    if not matched:
        raise RuntimeError("No generated images matched a caption key.")
    missing = len(gen_paths) - len(matched)
    if missing:
        log.warning("%d generated images had no caption and were skipped.", missing)

    scores: list[float] = []
    rows: list[tuple[str, float, float]] = []
    for i in range(0, len(matched), batch_size):
        chunk = matched[i : i + batch_size]
        imgs, texts, names = [], [], []
        for p, cap in chunk:
            img = _safe_load_rgb(p)
            if img is None:
                continue
            imgs.append(preprocess(img))
            texts.append(cap)
            names.append(p.name)
        if not imgs:
            continue
        with torch.no_grad():
            img_batch = torch.stack(imgs).to(device)
            tok = tokenizer(texts).to(device)
            img_emb = model.encode_image(img_batch).float()
            txt_emb = model.encode_text(tok).float()
            img_emb = img_emb / img_emb.norm(dim=-1, keepdim=True)
            txt_emb = txt_emb / txt_emb.norm(dim=-1, keepdim=True)
            cos = (img_emb * txt_emb).sum(dim=-1).clamp(min=0)
            batch_scores = (100.0 * cos).cpu()
        for name, s in zip(names, batch_scores.tolist()):
            scores.append(s)
            rows.append((name, s, s))
    return (sum(scores) / len(scores) if scores else 0.0), rows


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def _auto_device() -> str:
    try:
        import torch
    except ImportError:
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def evaluate(
    generated: Path,
    reference: Path,
    device: str | None,
    batch_size: int,
    fid_feature: int,
    captions_spec: Path | None,
    skip_fid: bool,
    per_image_csv: Path | None,
) -> EvalReport:
    device = device or _auto_device()
    gen_paths = list_images(generated)
    ref_paths = list_images(reference)
    log.info("Generated: %d images | Reference: %d images | device=%s",
             len(gen_paths), len(ref_paths), device)

    report = EvalReport(
        num_generated=len(gen_paths),
        num_reference=len(ref_paths),
        device=device,
        fid_feature_dim=fid_feature,
    )

    # Sample-size sanity for FID.
    if not skip_fid:
        if min(len(gen_paths), len(ref_paths)) < FID_MIN_RECOMMENDED:
            report.warnings.append(
                f"FID is biased for small samples; have "
                f"{min(len(gen_paths), len(ref_paths))} < {FID_MIN_RECOMMENDED} "
                "images. Treat the FID value as indicative only."
            )
        report.fid = compute_fid(gen_paths, ref_paths, device, batch_size, fid_feature)

    per_image_rows: list[tuple[str, float, float]] = []

    if captions_spec is not None:
        captions = load_captions(captions_spec, gen_paths)
        if not captions:
            report.warnings.append(
                "Captions provided but none matched; falling back to image-to-image CLIP."
            )
            captions_spec = None
        else:
            report.clip_mode = "text-to-image"
            score, per_image_rows = compute_clip_text_to_image(
                gen_paths, captions, device, batch_size
            )
            report.clip_text_score = score

    if captions_spec is None:
        report.clip_mode = "image-to-image"
        cen, near, per_image_rows = compute_clip_image_to_image(
            gen_paths, ref_paths, device, batch_size
        )
        report.clip_sim_to_centroid = cen
        report.clip_sim_to_nearest = near

    if per_image_csv is not None and per_image_rows:
        _write_per_image_csv(per_image_csv, report.clip_mode, per_image_rows)

    return report


def _write_per_image_csv(path: Path, mode: str, rows: list[tuple[str, float, float]]) -> None:
    import csv

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if mode == "text-to-image":
            writer.writerow(["image", "clip_text_score"])
            for name, score, _ in rows:
                writer.writerow([name, f"{score:.4f}"])
        else:
            writer.writerow(["image", "clip_sim_centroid", "clip_sim_nearest"])
            for name, cen, near in rows:
                writer.writerow([name, f"{cen:.6f}", f"{near:.6f}"])
    log.info("Wrote per-image scores -> %s", path)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        description="Evaluate generated fashion images (FID + CLIP score)."
    )
    p.add_argument("--generated", required=True, type=Path, help="Folder of generated images.")
    p.add_argument("--reference", required=True, type=Path, help="Folder of reference images.")
    p.add_argument("--out", type=Path, default=Path("reports/eval_report.json"))
    p.add_argument("--captions", type=Path, default=None,
                   help="JSON {file: prompt} or dir of <name>.txt for text-to-image CLIPScore.")
    p.add_argument("--per-image-csv", type=Path, default=None,
                   help="Optional CSV path for per-image CLIP scores.")
    p.add_argument("--device", default=None, help="cuda | mps | cpu (auto if omitted).")
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--fid-feature", type=int, default=2048, choices=[64, 192, 768, 2048])
    p.add_argument("--skip-fid", action="store_true", help="Skip FID (CLIP only).")
    args = p.parse_args(argv)

    report = evaluate(
        generated=args.generated,
        reference=args.reference,
        device=args.device,
        batch_size=args.batch_size,
        fid_feature=args.fid_feature,
        captions_spec=args.captions,
        skip_fid=args.skip_fid,
        per_image_csv=args.per_image_csv,
    )
    report.to_json(args.out)
    print(report.summary())
    log.info("Report written to %s", args.out)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
