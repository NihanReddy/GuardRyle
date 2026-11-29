from __future__ import annotations

import threading
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


class CrossEncoderReranker:
    """Lazy BGE cross-encoder used only for semantic review candidates."""

    def __init__(
        self,
        model_name: str = "BAAI/bge-reranker-v2-m3",
        *,
        threshold: float = 0.5,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Cross-encoder model name must not be empty.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Cross-encoder threshold must be between 0 and 1.")
        self.model_name = model_name
        self.threshold = threshold
        self._model: "CrossEncoder | None" = None
        self._lock = threading.RLock()

    def _load_model(self) -> "CrossEncoder":
        with self._lock:
            if self._model is None:
                try:
                    from sentence_transformers import CrossEncoder
                except ImportError as exc:
                    raise RuntimeError(
                        "sentence-transformers is required for cross-encoder reranking."
                    ) from exc
                self._model = CrossEncoder(self.model_name)
        return self._model

    def score(self, query: str, candidate: str) -> float:
        with self._lock:
            score = float(self._load_model().predict([(query, candidate)])[0])
        # BGE reranker returns logits. Convert them to a stable probability-like score.
        if score < 0.0 or score > 1.0:
            import math

            score = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, score))))
        return score
