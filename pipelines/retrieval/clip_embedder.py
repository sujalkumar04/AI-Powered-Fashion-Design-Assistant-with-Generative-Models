"""
CLIP embedder for cross-modal fashion retrieval.

Encodes images and text into the *same* normalized CLIP space, so a text query
can be matched directly against image vectors (and vice-versa). Used to build
and query the style index.

Heavy deps (torch, open_clip, PIL) are imported lazily.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import numpy as np
    from PIL.Image import Image

log = logging.getLogger("clip_embedder")

DEFAULT_MODEL = "ViT-B-32"
DEFAULT_PRETRAINED = "laion2b_s34b_b79k"


class CLIPEmbedder:
    """Lazily-loaded open_clip model producing L2-normalized embeddings."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        pretrained: str = DEFAULT_PRETRAINED,
        device: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.pretrained = pretrained
        self.device = device or self._auto_device()
        self.batch_size = batch_size
        self._model = None
        self._preprocess = None
        self._tokenizer = None
        self._dim: int | None = None

    @staticmethod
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

    def load(self) -> None:
        if self._model is not None:
            return
        import open_clip

        log.info("Loading CLIP %s/%s on %s", self.model_name, self.pretrained, self.device)
        model, _, preprocess = open_clip.create_model_and_transforms(
            self.model_name, pretrained=self.pretrained
        )
        self._model = model.eval().to(self.device)
        self._preprocess = preprocess
        self._tokenizer = open_clip.get_tokenizer(self.model_name)

    @property
    def dim(self) -> int:
        """Embedding dimensionality (probed once)."""
        if self._dim is None:
            self.load()
            self._dim = int(self._model.text_projection.shape[1]) if hasattr(
                self._model, "text_projection"
            ) else self.embed_texts(["probe"]).shape[1]
        return self._dim

    # -- encoders ----------------------------------------------------------- #
    def _open_rgb(self, image: "str | Path | Image"):
        from PIL import Image as PILImage

        if isinstance(image, (str, Path)):
            return PILImage.open(image).convert("RGB")
        return image.convert("RGB")

    def embed_images(
        self, images: Sequence["str | Path | Image"]
    ) -> "np.ndarray":
        """Return an (N, D) array of normalized image embeddings."""
        import numpy as np
        import torch

        self.load()
        out: list[np.ndarray] = []
        buffer = []
        for img in images:
            try:
                buffer.append(self._preprocess(self._open_rgb(img)))
            except Exception as exc:  # noqa: BLE001
                log.warning("Skipping unreadable image %s (%s)", img, type(exc).__name__)
                continue
            if len(buffer) == self.batch_size:
                out.append(self._flush_images(buffer))
                buffer = []
        if buffer:
            out.append(self._flush_images(buffer))
        if not out:
            return np.empty((0, self.dim), dtype=np.float32)
        return np.concatenate(out, axis=0)

    def _flush_images(self, buffer) -> "np.ndarray":
        import torch

        with torch.no_grad():
            batch = torch.stack(buffer).to(self.device)
            emb = self._model.encode_image(batch).float()
            emb = emb / emb.norm(dim=-1, keepdim=True)
        return emb.cpu().numpy()

    def embed_texts(self, texts: Sequence[str]) -> "np.ndarray":
        """Return an (N, D) array of normalized text embeddings."""
        import numpy as np
        import torch

        self.load()
        out = []
        for i in range(0, len(texts), self.batch_size):
            chunk = list(texts[i : i + self.batch_size])
            with torch.no_grad():
                tok = self._tokenizer(chunk).to(self.device)
                emb = self._model.encode_text(tok).float()
                emb = emb / emb.norm(dim=-1, keepdim=True)
            out.append(emb.cpu().numpy())
        return np.concatenate(out, axis=0) if out else np.empty((0, self.dim), dtype="float32")
