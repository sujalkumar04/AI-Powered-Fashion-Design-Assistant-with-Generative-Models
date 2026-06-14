"""
Generate a fashion lookbook: 20+ AI designs across categories, each saved with
its prompt, style metadata, and CLIP score, plus an HTML grid page.

Pipeline per design:
    fashion_prompts.build_prompt  ->  SDXLGenerator.generate
        ->  CLIP text-image score  ->  palette + occasion metadata
        ->  PNG + JSON sidecar  ->  manifest.json + metadata.csv  ->  lookbook.html

Modes
-----
  real (default): runs the actual SDXL + CLIP pipelines (needs GPU + models).
  --mock        : synthesizes placeholder swatch images with PIL and a
                  deterministic pseudo CLIP score — lets you produce and inspect
                  the full lookbook (metadata + HTML) without any heavy deps.

Usage
-----
    python scripts/generate_lookbook.py --out reports/lookbook              # real
    python scripts/generate_lookbook.py --mock --out reports/lookbook       # offline
    python scripts/generate_lookbook.py --steps 35 --width 1024 --height 1024
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import logging
from dataclasses import asdict, dataclass, field
from pathlib import Path

from pipelines.inference.fashion_prompts import build_prompt
from pipelines.retrieval.style_metadata import NAMED_COLORS, infer_occasion

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
log = logging.getLogger("lookbook")


# --------------------------------------------------------------------------- #
# Design plan (>20 designs across categories)
# --------------------------------------------------------------------------- #
@dataclass
class DesignSpec:
    id: str
    label: str           # display category (e.g. "Casual")
    template: str        # fashion_prompts category key
    color: str
    fabric: str
    style_modifier: str
    mock_colors: list[str]   # named colors used to synthesize the mock image
    garment: str | None = None
    seed: int = 0


# label -> list of (color, fabric, style_modifier, mock_colors, garment)
_PLAN: dict[str, tuple[str, list[tuple]]] = {
    "Casual": ("streetwear", [
        ("washed indigo", "soft denim", "relaxed weekend fit", ["navy", "white"], "denim jacket and tee"),
        ("sage green", "cotton jersey", "minimalist everyday", ["olive", "beige"], "oversized t-shirt dress"),
        ("dusty pink", "brushed fleece", "cozy loungewear", ["pink", "gray"], "knit sweater and joggers"),
    ]),
    "Streetwear": ("streetwear", [
        ("charcoal black", "heavyweight cotton", "techwear utilitarian", ["black", "gray"], "cargo hoodie set"),
        ("burnt orange", "nylon ripstop", "Y2K retro graphic", ["orange", "brown"], "windbreaker and shorts"),
        ("electric blue", "mesh and twill", "graffiti color-block", ["blue", "black"], "track jacket"),
    ]),
    "Ethnic": ("ethnic", [
        ("deep maroon and gold", "silk with zari", "Banarasi hand embroidery", ["maroon", "gold"], "embroidered lehenga"),
        ("royal blue", "georgette", "contemporary indo-western", ["navy", "gold"], "anarkali gown"),
        ("emerald green", "kanjivaram silk", "South Indian temple styling", ["green", "gold"], "draped saree"),
        ("ivory and rose", "chikankari cotton", "pastel festive", ["beige", "pink"], "kurta set"),
    ]),
    "Formal": ("formal", [
        ("navy blue", "fine wool", "power-dressing structured", ["navy", "white"], "tailored suit"),
        ("slate gray", "pinstripe wool", "double-breasted heritage", ["gray", "black"], "blazer and trousers"),
        ("camel", "crepe", "minimal monochrome", ["beige", "brown"], "belted pantsuit"),
    ]),
    "Evening": ("dress", [
        ("emerald green", "silk satin", "haute couture drape", ["green", "black"], "A-line evening gown"),
        ("ruby red", "velvet", "old-Hollywood glamour", ["red", "black"], "mermaid gown"),
        ("midnight black", "sequin mesh", "art-deco sparkle", ["black", "gold"], "cocktail dress"),
    ]),
    "Bridal": ("bridal", [
        ("ivory white", "lace and tulle", "romantic cathedral train", ["white", "beige"], "ball gown"),
        ("blush", "organza", "boho floral appliqué", ["pink", "white"], "A-line bridal dress"),
    ]),
    "Activewear": ("activewear", [
        ("slate teal", "performance knit", "seamless compression", ["teal", "black"], "sports set"),
        ("coral", "moisture-wicking lycra", "retro 80s aerobics", ["orange", "pink"], "leggings and crop"),
    ]),
    "Outerwear": ("outerwear", [
        ("camel tan", "gabardine", "longline belted trench", ["beige", "brown"], "trench coat"),
        ("forest green", "quilted nylon", "oversized puffer", ["green", "black"], "puffer jacket"),
    ]),
}


def build_specs(seed_base: int) -> list[DesignSpec]:
    specs: list[DesignSpec] = []
    i = 0
    for label, (template, variants) in _PLAN.items():
        for color, fabric, style_mod, mock_colors, garment in variants:
            specs.append(DesignSpec(
                id=f"{i:02d}_{label.lower()}",
                label=label, template=template, color=color, fabric=fabric,
                style_modifier=style_mod, mock_colors=mock_colors,
                garment=garment, seed=seed_base + i,
            ))
            i += 1
    return specs


# --------------------------------------------------------------------------- #
# Result
# --------------------------------------------------------------------------- #
@dataclass
class DesignResult:
    id: str
    label: str
    template: str
    prompt: str
    negative_prompt: str
    clip_caption: str
    clip_score: float
    color_palette: list[str]
    occasion: str
    fabric: str
    style_modifier: str
    seed: int
    image_file: str
    metadata: dict = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Mock image + score (offline mode)
# --------------------------------------------------------------------------- #
def _hex(name: str) -> str:
    rgb = NAMED_COLORS.get(name, (200, 200, 200))
    return "#%02x%02x%02x" % rgb


def mock_image(spec: DesignSpec, size: int = 768):
    """Synthesize a swatch-style placeholder image from the spec's colors."""
    from PIL import Image, ImageDraw

    colors = [NAMED_COLORS.get(c, (200, 200, 200)) for c in spec.mock_colors] or [(200, 200, 200)]
    c0 = colors[0]
    c1 = colors[1] if len(colors) > 1 else colors[0]

    img = Image.new("RGB", (size, size), c0)
    draw = ImageDraw.Draw(img)
    # vertical gradient c0 -> c1
    for y in range(size):
        t = y / size
        col = tuple(int(c0[k] * (1 - t) + c1[k] * t) for k in range(3))
        draw.line([(0, y), (size, y)], fill=col)
    # accent block (third color or c1)
    acc = colors[2] if len(colors) > 2 else c1
    draw.rectangle([size * 0.12, size * 0.62, size * 0.88, size * 0.82], fill=acc)
    # label text
    txt = f"{spec.label}\n{spec.color}"
    draw.rectangle([0, 0, size, 64], fill=(0, 0, 0))
    draw.text((16, 16), txt.replace("\n", "  ·  "), fill=(255, 255, 255))
    return img


def mock_clip_score(caption: str, seed: int) -> float:
    """Deterministic pseudo CLIP score in a realistic ~22-34 range."""
    h = hashlib.md5(f"{caption}:{seed}".encode()).hexdigest()
    frac = int(h[:8], 16) / 0xFFFFFFFF
    return round(22.0 + frac * 12.0, 2)


# --------------------------------------------------------------------------- #
# Real pipeline helpers (lazy)
# --------------------------------------------------------------------------- #
def compute_clip_score(embedder, image, caption: str) -> float:
    """CLIPScore: 100 * max(cos(image, caption), 0)."""
    import numpy as np

    img_emb = embedder.embed_images([image])
    txt_emb = embedder.embed_texts([caption])
    if len(img_emb) == 0 or len(txt_emb) == 0:
        return 0.0
    cos = float(np.dot(img_emb[0], txt_emb[0]))
    return round(100.0 * max(cos, 0.0), 2)


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
def generate_one(spec: DesignSpec, ctx: dict, args) -> DesignResult:
    prompt, negative = build_prompt(
        spec.template, style_modifier=spec.style_modifier,
        color=spec.color, fabric=spec.fabric, garment=spec.garment,
    )
    clip_caption = f"{spec.color} {spec.garment or spec.template}, {spec.label.lower()} fashion"

    if args.mock:
        image = mock_image(spec)
        clip_score = mock_clip_score(clip_caption, spec.seed)
        palette = spec.mock_colors
    else:
        result = ctx["generator"].generate(ctx["GenerationConfig"](
            prompt=prompt, negative_prompt=negative,
            num_inference_steps=args.steps, guidance_scale=args.guidance,
            width=args.width, height=args.height, seed=spec.seed,
        ))
        image = result.images[0]
        clip_score = compute_clip_score(ctx["embedder"], image, clip_caption)
        palette = ctx["extract_palette"](image, k=5) or spec.mock_colors

    occasion = infer_occasion(spec.label, spec.style_modifier, spec.fabric, prompt)

    img_dir = Path(args.out) / "images"
    img_dir.mkdir(parents=True, exist_ok=True)
    image_file = f"images/{spec.id}.png"
    image.save(Path(args.out) / image_file)

    return DesignResult(
        id=spec.id, label=spec.label, template=spec.template,
        prompt=prompt, negative_prompt=negative, clip_caption=clip_caption,
        clip_score=clip_score, color_palette=palette, occasion=occasion,
        fabric=spec.fabric, style_modifier=spec.style_modifier,
        seed=spec.seed, image_file=image_file,
        metadata={"mock": args.mock},
    )


def _build_context(args) -> dict:
    """Lazily construct the real-pipeline objects (skipped in mock mode)."""
    if args.mock:
        return {}
    from pipelines.inference.sdxl_generator import GenerationConfig, SDXLGenerator
    from pipelines.retrieval.clip_embedder import CLIPEmbedder
    from pipelines.retrieval.style_metadata import extract_palette

    return {
        "generator": SDXLGenerator(device=args.device),
        "embedder": CLIPEmbedder(device=args.device),
        "GenerationConfig": GenerationConfig,
        "extract_palette": extract_palette,
    }


# --------------------------------------------------------------------------- #
# Persistence
# --------------------------------------------------------------------------- #
def save_sidecar(result: DesignResult, out: Path) -> None:
    (out / "meta").mkdir(parents=True, exist_ok=True)
    (out / "meta" / f"{result.id}.json").write_text(
        json.dumps(asdict(result), indent=2), encoding="utf-8"
    )


def write_manifest(results: list[DesignResult], out: Path) -> None:
    (out / "manifest.json").write_text(
        json.dumps([asdict(r) for r in results], indent=2), encoding="utf-8"
    )
    with (out / "metadata.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["id", "category", "clip_score", "occasion", "palette", "seed", "prompt"])
        for r in results:
            w.writerow([r.id, r.label, r.clip_score, r.occasion,
                        ";".join(r.color_palette), r.seed, r.prompt])


# --------------------------------------------------------------------------- #
# HTML lookbook
# --------------------------------------------------------------------------- #
def render_html(results: list[DesignResult], out: Path) -> None:
    avg = sum(r.clip_score for r in results) / len(results) if results else 0
    by_cat: dict[str, int] = {}
    for r in results:
        by_cat[r.label] = by_cat.get(r.label, 0) + 1
    cat_summary = " · ".join(f"{k} ({v})" for k, v in sorted(by_cat.items()))

    cards = []
    for r in results:
        swatches = "".join(
            f'<span class="sw" style="background:{_hex(c)}" title="{html.escape(c)}"></span>'
            for c in r.color_palette
        )
        score_w = max(4, min(100, (r.clip_score - 15) / 25 * 100))
        cards.append(f"""
      <article class="card">
        <div class="imgwrap">
          <img src="{html.escape(r.image_file)}" alt="{html.escape(r.label)} design" loading="lazy">
          <span class="badge">{html.escape(r.label)}</span>
        </div>
        <div class="body">
          <div class="row"><span class="occasion">{html.escape(r.occasion)}</span>
            <span class="seed">seed {r.seed}</span></div>
          <div class="palette">{swatches}</div>
          <p class="prompt" title="{html.escape(r.prompt)}">{html.escape(r.prompt)}</p>
          <div class="score">
            <div class="bar"><div class="fill" style="width:{score_w:.0f}%"></div></div>
            <span class="num">CLIP {r.clip_score:.1f}</span>
          </div>
        </div>
      </article>""")

    page = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>AI Fashion Lookbook</title>
<style>
  :root {{ --bg:#0f1115; --card:#1a1d24; --muted:#8a93a6; --fg:#eef1f6; --accent:#e85d9c; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; background:var(--bg); color:var(--fg);
         font-family:-apple-system,Segoe UI,Roboto,Helvetica,Arial,sans-serif; }}
  header {{ padding:32px 28px 20px; border-bottom:1px solid #262a33; }}
  header h1 {{ margin:0 0 6px; font-size:26px; letter-spacing:.3px; }}
  header p {{ margin:2px 0; color:var(--muted); font-size:14px; }}
  .grid {{ display:grid; gap:20px; padding:28px;
          grid-template-columns:repeat(auto-fill,minmax(260px,1fr)); }}
  .card {{ background:var(--card); border:1px solid #262a33; border-radius:14px;
          overflow:hidden; display:flex; flex-direction:column;
          transition:transform .15s ease, box-shadow .15s ease; }}
  .card:hover {{ transform:translateY(-4px); box-shadow:0 10px 30px rgba(0,0,0,.4); }}
  .imgwrap {{ position:relative; aspect-ratio:1/1; background:#000; }}
  .imgwrap img {{ width:100%; height:100%; object-fit:cover; display:block; }}
  .badge {{ position:absolute; top:10px; left:10px; background:var(--accent);
           color:#fff; font-size:11px; font-weight:600; padding:4px 10px;
           border-radius:999px; text-transform:uppercase; letter-spacing:.4px; }}
  .body {{ padding:14px 14px 16px; display:flex; flex-direction:column; gap:10px; }}
  .row {{ display:flex; justify-content:space-between; align-items:center;
         font-size:12px; color:var(--muted); }}
  .occasion {{ color:#cfd6e4; font-weight:600; }}
  .palette {{ display:flex; gap:6px; }}
  .sw {{ width:18px; height:18px; border-radius:5px; border:1px solid #00000055; }}
  .prompt {{ font-size:12.5px; line-height:1.45; color:#c3cad8; margin:0;
            display:-webkit-box; -webkit-line-clamp:3; -webkit-box-orient:vertical;
            overflow:hidden; }}
  .score {{ display:flex; align-items:center; gap:8px; }}
  .bar {{ flex:1; height:6px; background:#2b2f39; border-radius:999px; overflow:hidden; }}
  .fill {{ height:100%; background:linear-gradient(90deg,#5d7ce8,#e85d9c); }}
  .num {{ font-size:11px; color:var(--muted); white-space:nowrap; }}
  footer {{ padding:18px 28px 40px; color:var(--muted); font-size:12px;
           border-top:1px solid #262a33; }}
</style>
</head>
<body>
  <header>
    <h1>👗 AI-Generated Fashion Lookbook</h1>
    <p>{len(results)} designs · avg CLIP score {avg:.1f}</p>
    <p>{html.escape(cat_summary)}</p>
  </header>
  <main class="grid">{''.join(cards)}
  </main>
  <footer>Generated by the AI-Powered Fashion Design Assistant. Each design lists its
    occasion, color palette, prompt, and CLIP text-image alignment score.</footer>
</body>
</html>
"""
    (out / "lookbook.html").write_text(page, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Generate an AI fashion lookbook.")
    p.add_argument("--out", default="reports/lookbook", help="Output directory.")
    p.add_argument("--mock", action="store_true", help="Offline placeholder mode.")
    p.add_argument("--steps", type=int, default=30)
    p.add_argument("--guidance", type=float, default=7.5)
    p.add_argument("--width", type=int, default=1024)
    p.add_argument("--height", type=int, default=1024)
    p.add_argument("--seed-base", type=int, default=1000)
    p.add_argument("--device", default=None)
    args = p.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    specs = build_specs(args.seed_base)
    log.info("Generating %d designs (%s mode) -> %s",
             len(specs), "mock" if args.mock else "real", out)

    ctx = _build_context(args)
    results: list[DesignResult] = []
    for n, spec in enumerate(specs, 1):
        log.info("[%d/%d] %s — %s", n, len(specs), spec.label, spec.color)
        result = generate_one(spec, ctx, args)
        save_sidecar(result, out)
        results.append(result)

    write_manifest(results, out)
    render_html(results, out)

    avg = sum(r.clip_score for r in results) / len(results)
    log.info("Done: %d designs, avg CLIP %.2f", len(results), avg)
    log.info("Lookbook: %s", (out / "lookbook.html").resolve())
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
