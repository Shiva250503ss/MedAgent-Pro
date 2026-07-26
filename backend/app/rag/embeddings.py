"""BGE-M3 embeddings.

BGE-M3 emits dense, sparse (lexical) and multi-vector representations from a
single forward pass, so hybrid retrieval needs only one model loaded rather
than a separate dense encoder plus a separate sparse encoder.

The model is loaded lazily and cached process-wide -- it is ~2.2GB and takes
tens of seconds to initialise, so it must never be constructed per request.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from app.config import settings
from app.logging_config import get_logger

if TYPE_CHECKING:  # pragma: no cover
    pass

logger = get_logger(__name__)


@dataclass(slots=True)
class EmbeddingResult:
    """Dense + sparse representation of one text."""

    dense: list[float]
    sparse: dict[int, float] = field(default_factory=dict)

    @property
    def sparse_indices(self) -> list[int]:
        return list(self.sparse.keys())

    @property
    def sparse_values(self) -> list[float]:
        return list(self.sparse.values())


def _to_sparse_dict(lexical_weights: dict[Any, Any]) -> dict[int, float]:
    """Normalise FlagEmbedding lexical weights into ``{int_token_id: weight}``.

    FlagEmbedding returns token ids as strings and weights as numpy floats;
    Qdrant needs plain ints and floats. Zero-weight entries are dropped since
    they contribute nothing to a sparse dot product.
    """
    out: dict[int, float] = {}
    for token_id, weight in lexical_weights.items():
        try:
            idx = int(token_id)
        except (TypeError, ValueError):
            continue
        w = float(weight)
        if w > 0.0:
            out[idx] = w
    return out


class BGEM3Embedder:
    """Thread-safe lazy wrapper around ``BGEM3FlagModel``."""

    def __init__(
        self,
        model_name: str | None = None,
        device: str | None = None,
        use_fp16: bool | None = None,
        max_length: int | None = None,
        batch_size: int | None = None,
    ) -> None:
        self.model_name = model_name or settings.embedding_model
        self.device = device or settings.embedding_device
        self.use_fp16 = settings.use_fp16 if use_fp16 is None else use_fp16
        self.max_length = max_length or settings.embedding_max_length
        self.batch_size = batch_size or settings.embedding_batch_size

        self._model: Any = None
        self._lock = threading.Lock()
        self._dim: int | None = None

    # ------------------------------------------------------------ loading
    def _ensure_loaded(self) -> Any:
        """Load the model once, under a lock (double-checked)."""
        if self._model is not None:
            return self._model

        with self._lock:
            if self._model is not None:
                return self._model

            logger.info(
                "loading_embedding_model",
                model=self.model_name,
                device=self.device,
                fp16=self.use_fp16,
            )
            # Imported lazily: pulling in FlagEmbedding drags in torch, which is
            # slow enough to matter at module-import time (e.g. during tests
            # that never touch embeddings).
            from FlagEmbedding import BGEM3FlagModel

            # fp16 is a no-op-to-harmful on CPU; guard it rather than trusting config.
            use_fp16 = self.use_fp16 and self.device != "cpu"

            self._model = BGEM3FlagModel(
                self.model_name,
                use_fp16=use_fp16,
                devices=self.device,
            )
            logger.info("embedding_model_loaded", model=self.model_name)
            return self._model

    @property
    def dimension(self) -> int:
        """Dense vector dimension (1024 for bge-m3)."""
        if self._dim is None:
            self._dim = len(self.embed_query("dimension probe").dense)
        return self._dim

    # ---------------------------------------------------------- embedding
    def _encode(self, texts: list[str], *, with_sparse: bool) -> list[EmbeddingResult]:
        if not texts:
            return []

        model = self._ensure_loaded()
        raw = model.encode(
            texts,
            batch_size=self.batch_size,
            max_length=self.max_length,
            return_dense=True,
            return_sparse=with_sparse,
            return_colbert_vecs=False,
        )

        dense_vecs = raw["dense_vecs"]
        lexical = raw.get("lexical_weights") if with_sparse else None

        results: list[EmbeddingResult] = []
        for i in range(len(texts)):
            sparse = _to_sparse_dict(lexical[i]) if lexical is not None else {}
            results.append(
                EmbeddingResult(
                    dense=[float(x) for x in dense_vecs[i]],
                    sparse=sparse,
                )
            )
        return results

    def embed_documents(self, texts: list[str]) -> list[EmbeddingResult]:
        """Embed a batch of documents (dense + sparse)."""
        return self._encode(texts, with_sparse=True)

    def embed_query(self, text: str) -> EmbeddingResult:
        """Embed a single query (dense + sparse)."""
        results = self._encode([text], with_sparse=True)
        if not results:
            raise ValueError("embedding produced no result for query")
        return results[0]


_embedder: BGEM3Embedder | None = None
_embedder_lock = threading.Lock()


def get_embedder() -> BGEM3Embedder:
    """Return the process-wide embedder singleton."""
    global _embedder
    if _embedder is None:
        with _embedder_lock:
            if _embedder is None:
                _embedder = BGEM3Embedder()
    return _embedder
