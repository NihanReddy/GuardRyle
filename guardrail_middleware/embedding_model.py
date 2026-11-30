from __future__ import annotations

import os
from typing import TYPE_CHECKING, Literal, Sequence

from .onnx_runtime import prepare_onnx_model

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

EmbeddingBackend = Literal["torch", "onnx"]


class EmbeddingModel:
    """Real sentence embedding model wrapper that fails explicitly."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        backend: EmbeddingBackend | None = None,
        *,
        onnx_quantize: bool = True,
        onnx_intra_op_num_threads: int = 4,
    ):
        selected_backend = backend or os.getenv("GUARDRYLE_EMBEDDING_BACKEND", "torch")
        if selected_backend not in ("torch", "onnx"):
            raise ValueError("GUARDRYLE_EMBEDDING_BACKEND must be 'torch' or 'onnx'.")
        self.model_name = model_name
        self.model_path = os.getenv("GUARDRYLE_EMBEDDING_MODEL_PATH", model_name)
        self.backend: EmbeddingBackend = selected_backend
        self.onnx_quantize = onnx_quantize
        self.onnx_intra_op_num_threads = onnx_intra_op_num_threads
        self._model: "SentenceTransformer | None" = None
        self._fallback_dimension = 384

    @property
    def dimension(self) -> int:
        if self._model is not None:
            return int(self._model.get_sentence_embedding_dimension())
        return self._fallback_dimension

    def _load_model(self) -> "SentenceTransformer":
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError("sentence-transformers is not installed.") from exc
            if self.backend == "onnx":
                model_path, model_kwargs = prepare_onnx_model(
                    self.model_path,
                    quantize=self.onnx_quantize,
                    intra_op_num_threads=self.onnx_intra_op_num_threads,
                )
                self._model = SentenceTransformer(
                    model_path,
                    backend=self.backend,
                    model_kwargs=model_kwargs,
                )
            else:
                self._model = SentenceTransformer(self.model_path, backend=self.backend)
        return self._model

    def embed(self, text: str) -> list[float]:
        return self.embed_many([text])[0]

    def embed_many(self, texts: Sequence[str]) -> list[list[float]]:
        cleaned_texts = [(text or "").strip() for text in texts]
        if not cleaned_texts:
            return []

        nonempty_texts = [text for text in cleaned_texts if text]
        if not nonempty_texts:
            zero_vector = [0.0] * self.dimension
            return [zero_vector.copy() for _ in cleaned_texts]

        model = self._load_model()
        embeddings = model.encode(
            nonempty_texts,
            batch_size=len(nonempty_texts),
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=False,
        )
        values = embeddings.tolist() if hasattr(embeddings, "tolist") else embeddings
        if len(values) != len(nonempty_texts):
            raise RuntimeError("Sentence Transformer returned an unexpected number of embeddings.")

        vectors = iter([[float(value) for value in vector] for vector in values])
        return [next(vectors) if text else [0.0] * self.dimension for text in cleaned_texts]
