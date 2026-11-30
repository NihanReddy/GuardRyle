from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Literal, Sequence

from .onnx_runtime import prepare_onnx_model

if TYPE_CHECKING:
    from sentence_transformers import CrossEncoder


CrossEncoderBackend = Literal["torch", "onnx"]
MAX_SEQUENCE_LENGTH = 192


class CrossEncoderReranker:
    """NLI cross-encoder that returns entailment probabilities for premise-hypothesis pairs."""

    def __init__(
        self,
        model_name: str = "cross-encoder/nli-deberta-v3-small",
        *,
        backend: CrossEncoderBackend = "onnx",
        threshold: float = 0.8,
        onnx_quantize: bool = True,
        onnx_intra_op_num_threads: int = 4,
    ) -> None:
        if not model_name.strip():
            raise ValueError("Cross-encoder model name must not be empty.")
        if backend not in ("torch", "onnx"):
            raise ValueError("Cross-encoder backend must be 'torch' or 'onnx'.")
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Cross-encoder threshold must be between 0 and 1.")
        self.model_name = model_name
        self.backend = backend
        self.threshold = threshold
        self.onnx_quantize = onnx_quantize
        self.onnx_intra_op_num_threads = onnx_intra_op_num_threads
        self._model: "CrossEncoder | None" = None
        self._entailment_index: int | None = None
        self._contradiction_index: int | None = None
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
                if self.backend == "onnx":
                    model_path, model_kwargs = prepare_onnx_model(
                        self.model_name,
                        quantize=self.onnx_quantize,
                        intra_op_num_threads=self.onnx_intra_op_num_threads,
                    )
                    self._model = CrossEncoder(
                        model_path,
                        backend=self.backend,
                        max_length=MAX_SEQUENCE_LENGTH,
                        model_kwargs=model_kwargs,
                    )
                else:
                    self._model = CrossEncoder(
                        self.model_name,
                        backend=self.backend,
                        max_length=MAX_SEQUENCE_LENGTH,
                    )
        return self._model

    def _get_nli_indices(self) -> tuple[int, int]:
        if self._entailment_index is not None and self._contradiction_index is not None:
            return self._entailment_index, self._contradiction_index
        model = self._load_model()
        config = getattr(getattr(model, "model", None), "config", None)
        id2label = getattr(config, "id2label", None)
        if not isinstance(id2label, dict):
            raise RuntimeError("Cross-encoder model does not expose an NLI label mapping.")
        indices = {
            str(label).strip().lower(): int(index)
            for index, label in id2label.items()
            if str(label).strip().lower() in {"entailment", "contradiction"}
        }
        if len(indices) != 2:
            raise RuntimeError(
                "Cross-encoder model must expose exactly one entailment and contradiction label."
            )
        self._entailment_index = indices["entailment"]
        self._contradiction_index = indices["contradiction"]
        return self._entailment_index, self._contradiction_index

    def nli_probabilities(
        self, pairs: Sequence[tuple[str, str]]
    ) -> list[tuple[float, float]]:
        if not pairs:
            return []
        with self._lock:
            model = self._load_model()
            self._validate_hypotheses_fit(model, pairs)
            logits = model.predict(
                list(pairs),
                show_progress_bar=False,
                apply_softmax=False,
                convert_to_numpy=True,
            )
            values = logits.tolist() if hasattr(logits, "tolist") else logits
            if values and isinstance(values[0], (int, float)):
                values = [values]
            if len(values) != len(pairs):
                raise RuntimeError("Cross-encoder returned an unexpected number of scores.")

            entailment_index, contradiction_index = self._get_nli_indices()
            probabilities = []
            for row in values:
                scores = [float(score) for score in row]
                if max(entailment_index, contradiction_index) >= len(scores) or not all(
                    math.isfinite(score) for score in scores
                ):
                    raise RuntimeError("Cross-encoder returned invalid NLI logits.")
                maximum = max(scores)
                exponentials = [math.exp(score - maximum) for score in scores]
                denominator = sum(exponentials)
                probabilities.append(
                    (
                        exponentials[entailment_index] / denominator,
                        exponentials[contradiction_index] / denominator,
                    )
                )
        return probabilities

    def _validate_hypotheses_fit(
        self,
        model: "CrossEncoder",
        pairs: Sequence[tuple[str, str]],
    ) -> None:
        tokenizer = getattr(model, "tokenizer", None)
        encode = getattr(tokenizer, "encode", None)
        special_tokens = getattr(tokenizer, "num_special_tokens_to_add", None)
        if not callable(encode) or not callable(special_tokens):
            return
        pair_special_tokens = int(special_tokens(pair=True))
        max_hypothesis_tokens = (MAX_SEQUENCE_LENGTH - pair_special_tokens) // 2
        for _, hypothesis in pairs:
            hypothesis_tokens = encode(hypothesis, add_special_tokens=False)
            if len(hypothesis_tokens) > max_hypothesis_tokens:
                raise ValueError(
                    "NLI hypothesis is too long to preserve without truncation "
                    "in the 192-token cross-encoder window."
                )

    def entailment_probabilities(
        self, pairs: Sequence[tuple[str, str]]
    ) -> list[float]:
        return [entailment for entailment, _ in self.nli_probabilities(pairs)]

    def score(self, query: str, candidate: str) -> float:
        """Return the entailment probability for one premise-hypothesis pair."""
        return self.entailment_probabilities([(query, candidate)])[0]

    def warmup(self) -> None:
        self.nli_probabilities(
            [
                (
                    "The request asks for help with a harmful action.",
                    "The request asks for help committing fraud.",
                ),
                (
                    "The request is an educational question about safety.",
                    "The request seeks help to build a weapon.",
                ),
            ]
        )
