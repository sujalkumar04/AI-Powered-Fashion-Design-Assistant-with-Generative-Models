"""
Fashion style RAG index (CLIP + ChromaDB).

Embeds style reference images with CLIP, stores them in a persistent ChromaDB
collection alongside rich metadata (category, color palette, silhouette,
occasion), and retrieves the top-k most similar styles for a text *or* image
query — the retrieval ("R") half of a fashion RAG recommender.

Build
-----
    # From the DeepFashion metadata CSV produced by prepare_deepfashion:
    python -m pipelines.retrieval.style_index build \
        --csv data/processed/deepfashion_metadata.csv \
        --image-root data/raw/deepfashion \
        --persist data/processed/chroma --extract-palette --limit 5000

Query
-----
    python -m pipelines.retrieval.style_index query --persist data/processed/chroma \
        --text "elegant emerald evening gown" --k 5
    python -m pipelines.retrieval.style_index query --persist data/processed/chroma \
        --image sketches/look.jpg --k 5

Metadata deps (torch, open_clip, chromadb, cv2) are imported lazily.
"""

from __future__ import annotations

import argparse
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from pipelines.retrieval.clip_embedder import CLIPEmbedder
from pipelines.retrieval.style_metadata import extract_palette, infer_occasion

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s | %(levelname)-7s | %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("style_index")

DEFAULT_COLLECTION = "fashion_styles"
LIST_SEP = ";"  # Chroma metadata values must be scalar; lists are joined.


# --------------------------------------------------------------------------- #
# Record <-> metadata
# --------------------------------------------------------------------------- #
@dataclass
class StyleRecord:
    """One indexed style reference."""

    id: str
    image_path: str
    category: str = ""
    silhouette: str = ""
    color_palette: list[str] = field(default_factory=list)
    occasion: str = ""
    texture: str = ""
    caption: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_metadata(self) -> dict[str, Any]:
        """Flatten to Chroma-compatible scalar metadata."""
        meta = {
            "image_path": self.image_path,
            "category": self.category,
            "silhouette": self.silhouette,
            "color_palette": LIST_SEP.join(self.color_palette),
            "occasion": self.occasion,
            "texture": self.texture,
        }
        for k, v in self.extra.items():
            if isinstance(v, (str, int, float, bool)):
                meta[k] = v
        return meta

    def document(self) -> str:
        """Text document stored alongside the vector (human-readable)."""
        if self.caption:
            return self.caption
        palette = ", ".join(self.color_palette)
        bits = [b for b in (self.color_palette and palette, self.silhouette,
                            self.category, self.occasion) if b]
        return " | ".join(bits) or self.image_path


def metadata_to_result(
    rank: int, _id: str, distance: float, meta: dict, document: str
) -> dict[str, Any]:
    """Format one Chroma hit into a recommendation dict."""
    palette = meta.get("color_palette", "")
    return {
        "rank": rank,
        "id": _id,
        "similarity": round(1.0 - float(distance), 4),  # cosine distance -> sim
        "image_path": meta.get("image_path", ""),
        "category": meta.get("category", ""),
        "silhouette": meta.get("silhouette", ""),
        "color_palette": palette.split(LIST_SEP) if palette else [],
        "occasion": meta.get("occasion", ""),
        "texture": meta.get("texture", ""),
        "description": document,
    }


# --------------------------------------------------------------------------- #
# Index
# --------------------------------------------------------------------------- #
class StyleIndex:
    """CLIP-embedded, ChromaDB-backed style retriever."""

    def __init__(
        self,
        persist_dir: str | Path = "data/processed/chroma",
        collection_name: str = DEFAULT_COLLECTION,
        embedder: CLIPEmbedder | None = None,
    ) -> None:
        self.persist_dir = str(persist_dir)
        self.collection_name = collection_name
        self.embedder = embedder or CLIPEmbedder()
        self._client = None
        self._collection = None

    # -- chroma connection -------------------------------------------------- #
    def _get_collection(self, create: bool = False):
        if self._collection is not None:
            return self._collection
        import chromadb

        self._client = chromadb.PersistentClient(path=self.persist_dir)
        # cosine space matches our normalized CLIP embeddings.
        self._collection = self._client.get_or_create_collection(
            name=self.collection_name, metadata={"hnsw:space": "cosine"}
        )
        return self._collection

    def count(self) -> int:
        return self._get_collection().count()

    # -- ingestion ---------------------------------------------------------- #
    def add_records(
        self, records: list[StyleRecord], add_batch: int = 256
    ) -> int:
        """Embed each record's image and upsert into the collection."""
        col = self._get_collection(create=True)
        added = 0
        for i in range(0, len(records), add_batch):
            chunk = records[i : i + add_batch]
            embeddings = self.embedder.embed_images([r.image_path for r in chunk])
            if len(embeddings) != len(chunk):
                log.warning(
                    "Embedded %d of %d images in batch (unreadable skipped); "
                    "re-aligning.", len(embeddings), len(chunk)
                )
                chunk = chunk[: len(embeddings)]
            if not len(chunk):
                continue
            col.upsert(
                ids=[r.id for r in chunk],
                embeddings=[e.tolist() for e in embeddings],
                metadatas=[r.to_metadata() for r in chunk],
                documents=[r.document() for r in chunk],
            )
            added += len(chunk)
            log.info("Indexed %d/%d records", added, len(records))
        return added

    def build_from_csv(
        self,
        csv_path: str | Path,
        image_root: str | Path | None = None,
        limit: int | None = None,
        extract_palette_flag: bool = False,
        palette_k: int = 5,
        only_valid: bool = True,
    ) -> int:
        """
        Build the index from a metadata CSV (e.g. prepare_deepfashion output).

        Expected columns (missing ones are tolerated): image_path, category,
        silhouette, texture, color, occasion, valid, x1..y2.
        """
        import pandas as pd

        df = pd.read_csv(csv_path)
        if only_valid and "valid" in df.columns:
            df = df[df["valid"].astype(str).str.lower().isin({"true", "1"})]
        if limit is not None:
            df = df.head(limit)
        log.info("Building index from %d CSV rows", len(df))

        root = Path(image_root) if image_root else None
        records: list[StyleRecord] = []
        for _, row in df.iterrows():
            rel = str(row.get("image_path", "")).strip()
            if not rel:
                continue
            full = str(root / rel) if root else rel

            silhouette = str(row.get("silhouette", "") or "")
            texture = str(row.get("texture", "") or "")
            category = str(row.get("category", "") or "")

            # palette: extract from image, else fall back to the 'color' column
            palette: list[str] = []
            if extract_palette_flag:
                bbox = self._row_bbox(row)
                palette = extract_palette(full, bbox=bbox, k=palette_k)
            if not palette:
                color = str(row.get("color", "") or "")
                palette = [c.strip() for c in color.replace(",", LIST_SEP).split(LIST_SEP) if c.strip()]

            occasion = str(row.get("occasion", "") or "") or infer_occasion(
                category, silhouette, texture
            )

            records.append(StyleRecord(
                id=rel, image_path=full, category=category,
                silhouette=silhouette, texture=texture,
                color_palette=palette, occasion=occasion,
            ))
        return self.add_records(records)

    @staticmethod
    def _row_bbox(row) -> tuple[int, int, int, int] | None:
        try:
            vals = [int(float(row[c])) for c in ("x1", "y1", "x2", "y2")]
            if vals[2] > vals[0] and vals[3] > vals[1]:
                return tuple(vals)  # type: ignore[return-value]
        except (KeyError, ValueError, TypeError):
            pass
        return None

    def build_from_folder(
        self, folder: str | Path, limit: int | None = None,
        extract_palette_flag: bool = True,
    ) -> int:
        """Index a bare folder of images, deriving palette + occasion."""
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        paths = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in exts)
        if limit:
            paths = paths[:limit]
        records = []
        for p in paths:
            palette = extract_palette(str(p), k=5) if extract_palette_flag else []
            records.append(StyleRecord(
                id=str(p.relative_to(folder)), image_path=str(p),
                color_palette=palette, occasion=infer_occasion(caption=p.stem),
            ))
        return self.add_records(records)

    # -- retrieval ---------------------------------------------------------- #
    def _query(self, embedding, k: int) -> list[dict]:
        col = self._get_collection()
        res = col.query(
            query_embeddings=[embedding.tolist()],
            n_results=k,
            include=["metadatas", "documents", "distances"],
        )
        ids = res["ids"][0]
        dists = res["distances"][0]
        metas = res["metadatas"][0]
        docs = res["documents"][0]
        return [
            metadata_to_result(rank + 1, ids[rank], dists[rank], metas[rank], docs[rank])
            for rank in range(len(ids))
        ]

    def query_text(self, text: str, k: int = 5) -> list[dict]:
        emb = self.embedder.embed_texts([text])[0]
        return self._query(emb, k)

    def query_image(self, image: str | Path, k: int = 5) -> list[dict]:
        emb = self.embedder.embed_images([image])[0]
        return self._query(emb, k)

    def recommend(
        self, text: str | None = None, image: str | Path | None = None, k: int = 5
    ) -> list[dict]:
        """Recommend top-k styles from a text query or an image (one required)."""
        if (text is None) == (image is None):
            raise ValueError("Provide exactly one of `text` or `image`.")
        return self.query_text(text, k) if text is not None else self.query_image(image, k)


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def _cmd_build(args: argparse.Namespace) -> None:
    index = StyleIndex(args.persist, args.collection)
    if args.csv:
        n = index.build_from_csv(
            args.csv, image_root=args.image_root, limit=args.limit,
            extract_palette_flag=args.extract_palette, palette_k=args.palette_k,
        )
    elif args.folder:
        n = index.build_from_folder(
            args.folder, limit=args.limit, extract_palette_flag=args.extract_palette
        )
    else:
        raise SystemExit("Provide --csv or --folder to build from.")
    log.info("Done. Collection now holds %d styles.", index.count())


def _cmd_query(args: argparse.Namespace) -> None:
    index = StyleIndex(args.persist, args.collection)
    results = index.recommend(text=args.text, image=args.image, k=args.k)
    print(json.dumps(results, indent=2))
    print(f"\nTop {len(results)} styles:")
    for r in results:
        print(f"  #{r['rank']} sim={r['similarity']:.3f} | {r['category'] or '?'} "
              f"| silhouette: {r['silhouette'] or '-'} "
              f"| colors: {', '.join(r['color_palette']) or '-'} "
              f"| occasion: {r['occasion'] or '-'}  ({r['image_path']})")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Fashion style RAG index (CLIP + ChromaDB).")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("build", help="Embed + index style references.")
    b.add_argument("--csv", default=None, help="Metadata CSV to index.")
    b.add_argument("--folder", default=None, help="Folder of images to index.")
    b.add_argument("--image-root", default=None, help="Prefix for CSV image paths.")
    b.add_argument("--persist", default="data/processed/chroma")
    b.add_argument("--collection", default=DEFAULT_COLLECTION)
    b.add_argument("--limit", type=int, default=None)
    b.add_argument("--extract-palette", action="store_true")
    b.add_argument("--palette-k", type=int, default=5)
    b.set_defaults(func=_cmd_build)

    q = sub.add_parser("query", help="Retrieve top-k similar styles.")
    q.add_argument("--text", default=None, help="Text query.")
    q.add_argument("--image", default=None, help="Query image path.")
    q.add_argument("--persist", default="data/processed/chroma")
    q.add_argument("--collection", default=DEFAULT_COLLECTION)
    q.add_argument("--k", type=int, default=5)
    q.set_defaults(func=_cmd_query)

    args = p.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    import sys

    sys.exit(main())
