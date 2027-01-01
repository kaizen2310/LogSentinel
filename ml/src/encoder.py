"""Template encoder with lazy CPU MiniLM loading, bounded delta_t scaling, and LRU caching.

Drop-in upgrade for ``ml/src/encoder.py``.
Change vs v1:
- Adds ``normalize_delta_t(delta_t_sec, max_delta_t_sec=3600.0)`` scaling ``log1p(dt)``
  into ``[0.0, 1.0]`` so timing spikes match the scale of ``level`` (``[0.0, 1.0]``)
  and unit-norm MiniLM embeddings instead of exploding to ``10.0+``.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from collections.abc import Callable

import numpy as np

LEVEL_TO_ID: dict[str, float] = {
    "DEBUG": 0.0,
    "INFO": 0.2,
    "WARN": 0.5,
    "ERROR": 0.75,
    "CRITICAL": 1.0,
    "UNKNOWN": 0.35,
}
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
DEFAULT_EMBEDDING_DIM = 384
DEFAULT_MAX_DELTA_T_SEC = 3600.0


def normalize_level(level: str | None) -> float:
    """Map canonical log level string to a normalized float in [0.0, 1.0]."""
    if not level:
        return LEVEL_TO_ID["UNKNOWN"]
    return LEVEL_TO_ID.get(level.upper(), LEVEL_TO_ID["UNKNOWN"])


def normalize_delta_t(delta_t_sec: float, max_delta_t_sec: float = DEFAULT_MAX_DELTA_T_SEC) -> float:
    """Map ``delta_t_sec >= 0`` smoothly into ``[0.0, 1.0]`` via capped ``log1p`` scaling."""
    dt = max(0.0, float(delta_t_sec))
    denom = float(np.log1p(max(1.0, float(max_delta_t_sec))))
    return float(min(1.0, np.log1p(dt) / denom))


def _hash_fallback_embedding(text: str, dim: int = DEFAULT_EMBEDDING_DIM) -> np.ndarray:
    """Deterministic unit-norm pseudo-embedding for offline unit tests."""
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    seed = int.from_bytes(digest[:8], "big")
    rng = np.random.default_rng(seed)
    vec = rng.standard_normal(dim).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 0.0:
        vec /= norm
    return vec


class TemplateEncoder:
    """Encodes log templates lazily on CPU with an in-memory LRU cache."""

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL_NAME,
        embedding_dim: int = DEFAULT_EMBEDDING_DIM,
        cache_size: int = 4096,
        use_fallback: bool = False,
        embed_fn: Callable[[str], np.ndarray] | None = None,
        max_delta_t_sec: float = DEFAULT_MAX_DELTA_T_SEC,
        scale_delta_t: bool = True,
    ) -> None:
        if cache_size < 1:
            raise ValueError(f"cache_size must be >= 1, got {cache_size}")
        if embedding_dim < 1:
            raise ValueError(f"embedding_dim must be >= 1, got {embedding_dim}")

        self.model_name = model_name
        self.embedding_dim = embedding_dim
        self.cache_size = cache_size
        self.use_fallback = use_fallback
        self._embed_fn = embed_fn
        self.max_delta_t_sec = max_delta_t_sec
        self.scale_delta_t = scale_delta_t
        self._model = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def feature_dim(self) -> int:
        """Total step feature dimension: embedding + scaled log1p(delta_t_sec) + level."""
        return self.embedding_dim + 2

    def _ensure_model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name, device="cpu")
        return self._model

    def _compute_embedding(self, template: str) -> np.ndarray:
        if self._embed_fn is not None:
            vec = np.asarray(self._embed_fn(template), dtype=np.float32)
        elif self.use_fallback:
            vec = _hash_fallback_embedding(template, self.embedding_dim)
        else:
            model = self._ensure_model()
            encoded = model.encode(
                template,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            vec = np.asarray(encoded, dtype=np.float32)

        if vec.shape != (self.embedding_dim,):
            raise ValueError(
                f"Expected embedding shape ({self.embedding_dim},), got {vec.shape}"
            )
        return vec

    def encode_template(self, template_hash: str, template: str) -> np.ndarray:
        """Return cached embedding vector for ``template_hash`` (computing on miss)."""
        cached = self._cache.get(template_hash)
        if cached is not None:
            self.cache_hits += 1
            self._cache.move_to_end(template_hash)
            return cached

        self.cache_misses += 1
        vec = self._compute_embedding(template)
        self._cache[template_hash] = vec
        self._cache.move_to_end(template_hash)
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return vec

    def build_step_vector(
        self,
        embedding: np.ndarray,
        level: str | None,
        delta_t_sec: float,
    ) -> np.ndarray:
        """Append scaled ``log1p(delta_t_sec)`` and normalized level ID to an embedding."""
        if self.scale_delta_t:
            dt_feature = normalize_delta_t(delta_t_sec, self.max_delta_t_sec)
        else:
            dt_feature = float(np.log1p(max(0.0, float(delta_t_sec))))
        level_feature = normalize_level(level)
        scalars = np.array([dt_feature, level_feature], dtype=np.float32)
        return np.concatenate([embedding.astype(np.float32, copy=False), scalars], axis=0)

    def encode_step(
        self,
        template_hash: str,
        template: str,
        level: str | None,
        delta_t_sec: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return both the cached embedding (E,) and full step vector (E+2,)."""
        embedding = self.encode_template(template_hash, template)
        step_vec = self.build_step_vector(embedding, level, delta_t_sec)
        return embedding, step_vec

    def cache_stats(self) -> dict[str, int]:
        """Expose cache hit/miss metrics for health and observability."""
        return {
            "size": len(self._cache),
            "max_size": self.cache_size,
            "hits": self.cache_hits,
            "misses": self.cache_misses,
        }