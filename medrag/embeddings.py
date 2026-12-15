"""Swappable embedding backends.

Two backends ship with the project:

* ``sentence-transformers``: the default. A small multilingual model that runs
  on CPU (about 470 MB of weights, no GPU, no API key).
* ``hashing``: a deterministic character n-gram hashing encoder written in
  numpy. It is not competitive on quality; it exists so the test suite and CI
  can run the whole pipeline without downloading a model.

To add another backend, implement ``encode`` (returning an L2-normalised
float32 matrix) and register it in ``build_backend``.
"""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import Any, Protocol, Sequence

import numpy as np

from .arabic import normalize
from .config import EmbeddingConfig


class EmbeddingBackend(Protocol):
    name: str
    dim: int

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Return an (len(texts), dim) float32 matrix with unit rows."""
        ...


def _l2_normalise(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return (matrix / norms).astype(np.float32, copy=False)


@dataclass
class SentenceTransformerBackend:
    """sentence-transformers wrapper. The model is loaded on first use."""

    model_name: str
    device: str = "cpu"
    max_seq_length: int | None = 128
    name: str = field(init=False)
    dim: int = field(init=False, default=0)
    _model: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        self.name = f"sentence-transformers:{self.model_name}"

    def _load(self) -> Any:
        if self._model is not None:
            return self._model
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        from sentence_transformers import SentenceTransformer  # lazy: torch is heavy

        model = SentenceTransformer(self.model_name, device=self.device)
        if self.max_seq_length:
            model.max_seq_length = self.max_seq_length
        self._model = model
        getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
        self.dim = int(getter())
        return model

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        model = self._load()
        vectors = model.encode(
            list(texts),
            batch_size=batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


@dataclass
class HashingBackend:
    """Character n-gram hashing encoder (numpy only, fully deterministic).

    Each text is normalised, cut into character 3-grams, and each n-gram is
    hashed with blake2b into a fixed number of buckets with a signed
    contribution. This gives a stable hybrid that needs no model download; it
    is a fallback for tests, not a quality option.
    """

    dim: int = 512
    ngram: int = 3
    name: str = field(init=False)

    def __post_init__(self) -> None:
        self.name = f"hashing-char{self.ngram}-{self.dim}"

    def _encode_one(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        compact = normalize(text).replace(" ", "_") or "_"
        if len(compact) < self.ngram:
            compact = compact * self.ngram
        for start in range(len(compact) - self.ngram + 1):
            gram = compact[start : start + self.ngram]
            digest = hashlib.blake2b(gram.encode("utf-8"), digest_size=8).digest()
            bucket = int.from_bytes(digest[:4], "big") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[bucket] += sign
        return vector

    def encode(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        matrix = np.empty((len(texts), self.dim), dtype=np.float32)
        for index, text in enumerate(texts):
            matrix[index] = self._encode_one(text)
        return _l2_normalise(matrix)


def build_backend(cfg: EmbeddingConfig) -> EmbeddingBackend:
    backend = cfg.backend.lower().strip()
    if backend in {"sentence-transformers", "sentence_transformers", "st"}:
        return SentenceTransformerBackend(
            model_name=cfg.model_name,
            device=cfg.device,
            max_seq_length=cfg.max_seq_length,
        )
    if backend in {"hashing", "hash"}:
        return HashingBackend(dim=cfg.hashing_dim)
    raise ValueError(
        f"unknown embedding backend {cfg.backend!r}; expected 'sentence-transformers' or 'hashing'"
    )
