"""Embedding providers with graceful degradation.

Priority chain (``auto_provider``):

1. **Vertex AI** (``text-embedding-005``) — if ``google-cloud-aiplatform`` is
   installed and ADC credentials resolve.
2. **sentence-transformers** (``all-MiniLM-L6-v2`` by default) — local, no
   network at inference time once the model is cached.
3. **Hashing embedder** — pure-numpy char-n-gram TF hashing. Deterministic,
   dependency-free, always available. Quality is far below the neural
   options; it exists so the harness (and its test suite) runs anywhere,
   and its use is loudly logged.

All providers return L2-normalized float32 matrices, so cosine similarity
is a plain dot product downstream.

Similarity thresholds are provider-dependent: neural embeddings and hashing
embeddings live on different scales. Calibrate thresholds per provider
(see ``stats.calibrate_threshold``) instead of hard-coding one number.
"""

from __future__ import annotations

import hashlib
import logging
import re
from typing import Protocol, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class EmbeddingProvider(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(m, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (m / norms).astype(np.float32)


# ------------------------------------------------------------------ vertex


class VertexEmbeddings:
    """Vertex AI text embeddings. Requires google-cloud-aiplatform + ADC."""

    name = "vertex"

    def __init__(self, model: str = "text-embedding-005", batch_size: int = 32):
        from vertexai.language_models import TextEmbeddingModel  # lazy

        self._model = TextEmbeddingModel.from_pretrained(model)
        self._batch = batch_size

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors: list[list[float]] = []
        for i in range(0, len(texts), self._batch):
            chunk = list(texts[i : i + self._batch])
            vectors.extend(e.values for e in self._model.get_embeddings(chunk))
        return _normalize(np.array(vectors, dtype=np.float32))


# --------------------------------------------------- sentence-transformers


class SentenceTransformerEmbeddings:
    name = "sentence-transformers"

    def __init__(self, model: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # lazy

        self._model = SentenceTransformer(model)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        return _normalize(
            np.asarray(self._model.encode(list(texts), show_progress_bar=False))
        )


# ----------------------------------------------------------------- hashing


class HashingEmbeddings:
    """Char n-gram term-frequency hashing. Deterministic, offline, last resort."""

    name = "hashing"

    def __init__(self, dim: int = 1024, ngram: tuple[int, int] = (3, 5)):
        self.dim = dim
        self.ngram = ngram

    def _tokens(self, text: str):
        text = re.sub(r"\s+", " ", text.lower()).strip()
        lo, hi = self.ngram
        for n in range(lo, hi + 1):
            for i in range(max(0, len(text) - n + 1)):
                yield text[i : i + n]

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        m = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in self._tokens(text):
                h = int.from_bytes(
                    hashlib.blake2b(tok.encode(), digest_size=8).digest(), "big"
                )
                m[row, h % self.dim] += 1.0
        return _normalize(m)


# -------------------------------------------------------------------- auto


def auto_provider(prefer: Sequence[str] = ("vertex", "sentence-transformers", "hashing")) -> EmbeddingProvider:
    """First provider in ``prefer`` that initializes successfully."""
    factories = {
        "vertex": VertexEmbeddings,
        "sentence-transformers": SentenceTransformerEmbeddings,
        "hashing": HashingEmbeddings,
    }
    errors: list[str] = []
    for name in prefer:
        factory = factories.get(name)
        if factory is None:
            errors.append(f"{name}: unknown provider")
            continue
        try:
            provider = factory()
            if name == "hashing":
                logger.warning(
                    "Falling back to the hashing embedder — similarity quality is "
                    "degraded; install sentence-transformers or configure Vertex AI. "
                    "(%s)",
                    "; ".join(errors) or "explicitly requested",
                )
            else:
                logger.info("Using embedding provider: %s", name)
            return provider
        except Exception as exc:  # noqa: BLE001 — any init failure means "try next"
            errors.append(f"{name}: {type(exc).__name__}: {exc}")
    raise RuntimeError("No embedding provider available: " + "; ".join(errors))
