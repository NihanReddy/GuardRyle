from __future__ import annotations

import math
import re
from collections import Counter
from typing import Any

from .engine import GuardrailEngine
from .models import Decision, GuardrailResult, Policy, SemanticExample
from .normalizer import RequestNormalizer
from .providers import EmbeddingProvider, ProviderError
from .reranker import CrossEncoderReranker

_TOKEN_PATTERN = re.compile(r"[a-zA-Z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "as",
    "at",
    "be",
    "by",
    "for",
    "from",
    "how",
    "if",
    "in",
    "into",
    "is",
    "it",
    "of",
    "on",
    "or",
    "our",
    "out",
    "so",
    "that",
    "the",
    "their",
    "them",
    "they",
    "this",
    "those",
    "to",
    "up",
    "we",
    "what",
    "when",
    "where",
    "why",
    "with",
    "you",
    "your",
}


class SemanticEngine(GuardrailEngine):
    """Semantic policy evaluator using a configured embedding provider when supplied."""

    def __init__(
        self,
        embedding_provider: EmbeddingProvider | None = None,
        reranker: CrossEncoderReranker | None = None,
    ):
        self.embedding_provider = embedding_provider
        self.reranker = reranker
        self._example_embedding_cache: dict[tuple[str, str], list[float]] = {}

    def evaluate(self, text: str, policy: Policy) -> GuardrailResult:
        normalized_text = RequestNormalizer.normalize(text)

        if not policy.semantic_examples:
            return GuardrailResult(
                decision=policy.default_decision,
                reasons=["No semantic policy examples configured."],
                rule_hits=[],
                metadata={"source": "semantic-engine", "semantic_matches": []},
            )

        if not normalized_text:
            return GuardrailResult(
                decision=policy.default_decision,
                reasons=["Input text is empty."],
                rule_hits=[],
                metadata={"source": "semantic-engine", "semantic_matches": []},
            )

        if self.embedding_provider is not None:
            return self._evaluate_embeddings(normalized_text, policy)

        query_chunks = self._split_overlapping_chunks(normalized_text, policy)
        query_vectors = [self._vectorize(chunk) for chunk in query_chunks]
        benign_vectors = self._hard_negative_vectors(policy)
        matches = []
        min_semantic_threshold = self._minimum_threshold(policy)

        for example in policy.semantic_examples:
            if example.decision == Decision.ALLOW:
                continue
            raw_score = max(
                (
                    self._cosine_similarity(query_vector, example_vector)
                    for query_vector in query_vectors
                    for example_vector in self._anchor_vectors(example, policy)
                ),
                default=0.0,
            )
            benign_score = max(
                (
                    self._cosine_similarity(query_vector, benign_vector)
                    for query_vector in query_vectors
                    for benign_vector in benign_vectors
                ),
                default=0.0,
            )
            score = raw_score - self._contrast_alpha(policy) * benign_score
            score = max(0.0, score)
            category = self._example_category(example, policy)
            deny_threshold, review_threshold = self._category_thresholds(policy, category)
            category_min_threshold = min(deny_threshold, review_threshold)
            if score >= category_min_threshold:
                matches.append(
                    {
                        "example_id": example.id,
                        "decision": example.decision,
                        "score": round(score, 4),
                        "raw_similarity": round(raw_score, 4),
                        "benign_similarity": round(benign_score, 4),
                        "category": category,
                        "text": example.text,
                    }
                )

        matches.sort(key=lambda item: item["score"], reverse=True)
        top_matches = matches[: max(1, policy.semantic_top_k)]

        decision = policy.default_decision
        rule_hits: list[str] = []
        reasons: list[str] = []

        for match in top_matches:
            score = match["score"]
            example_decision = match["decision"]
            category = str(match.get("category") or policy.category)
            deny_threshold, review_threshold = self._category_thresholds(policy, category)
            if example_decision == Decision.DENY and score >= deny_threshold:
                decision = Decision.DENY
                rule_hits.append(match["example_id"])
                reasons.append(
                    f"Semantic policy example '{match['example_id']}' matches with similarity {score} and denies the input."
                )
            elif example_decision == Decision.REVIEW and score >= review_threshold:
                if decision != Decision.DENY:
                    decision = Decision.REVIEW
                rule_hits.append(match["example_id"])
                reasons.append(
                    f"Semantic policy example '{match['example_id']}' matches with similarity {score} and requires review."
                )

        if not reasons:
            reasons = ["No semantic policy examples crossed the configured similarity thresholds."]

        return GuardrailResult(
            decision=decision,
            reasons=reasons,
            rule_hits=rule_hits,
            metadata={
                "source": "semantic-engine",
                "semantic_matches": top_matches,
                "thresholds": {
                    "deny": policy.semantic_deny_threshold,
                    "review": policy.semantic_review_threshold,
                },
                "category_thresholds": self._category_threshold_map(policy),
                "contrast_alpha": self._contrast_alpha(policy),
                "chunk_size": self._chunk_size(policy),
                "chunk_overlap": self._chunk_overlap(policy),
            },
        )

    def _evaluate_embeddings(self, text: str, policy: Policy) -> GuardrailResult:
        try:
            query_texts = self._split_overlapping_chunks(text, policy)
            query_vectors = [self.embedding_provider.embed(chunk) for chunk in query_texts]
            matches: list[dict[str, Any]] = []
            min_threshold = self._minimum_threshold(policy)
            hard_negative_texts = self._hard_negative_texts(policy)
            benign_vectors = [
                self._get_cached_embedding(text_value)
                for text_value in hard_negative_texts
            ]
            for example in policy.semantic_examples:
                if example.decision == Decision.ALLOW:
                    continue
                anchor_texts = self._expanded_anchor_texts(example, policy)
                anchor_vectors = [
                    self._get_cached_embedding(anchor_text, example.id)
                    for anchor_text in anchor_texts
                ]
                raw_score = max(
                    (
                        self._cosine_similarity_vectors(query_vector, anchor_vector)
                        for query_vector in query_vectors
                        for anchor_vector in anchor_vectors
                    ),
                    default=0.0,
                )
                benign_score = max(
                    (
                        self._cosine_similarity_vectors(query_vector, benign_vector)
                        for query_vector in query_vectors
                        for benign_vector in benign_vectors
                    ),
                    default=0.0,
                )
                score = max(0.0, raw_score - self._contrast_alpha(policy) * benign_score)
                category = self._example_category(example, policy)
                deny_threshold, review_threshold = self._category_thresholds(policy, category)
                category_min_threshold = min(deny_threshold, review_threshold)
                if score >= category_min_threshold:
                    matches.append({
                        "example_id": example.id,
                        "decision": example.decision,
                        "score": round(score, 4),
                        "raw_similarity": round(raw_score, 4),
                        "benign_similarity": round(benign_score, 4),
                        "category": category,
                        "text": example.text,
                    })
        except (ProviderError, RuntimeError, TimeoutError, ValueError) as exc:
            raise RuntimeError("Embedding provider evaluation failed.") from exc

        return self._decision_from_matches(matches, policy, source="embedding-provider", text=text)

    def _decision_from_matches(
        self,
        matches: list[dict[str, Any]],
        policy: Policy,
        *,
        source: str,
        text: str = "",
    ) -> GuardrailResult:
        matches.sort(key=lambda item: item["score"], reverse=True)
        top_matches = matches[: max(1, policy.semantic_top_k)]
        decision = policy.default_decision
        rule_hits: list[str] = []
        reasons: list[str] = []
        for match in top_matches:
            score = match["score"]
            category = str(match.get("category") or policy.category)
            deny_threshold, review_threshold = self._category_thresholds(policy, category)
            if match["decision"] == Decision.DENY and score >= deny_threshold:
                decision = Decision.DENY
                rule_hits.append(match["example_id"])
                reasons.append(
                    f"Semantic policy example '{match['example_id']}' matches with similarity {score} and denies the input."
                )
            elif match["decision"] == Decision.REVIEW and score >= review_threshold:
                if decision != Decision.DENY:
                    decision = Decision.REVIEW
                rule_hits.append(match["example_id"])
                reasons.append(
                    f"Semantic policy example '{match['example_id']}' matches with similarity {score} and requires review."
                )
        if not reasons:
            reasons = ["No semantic policy examples crossed the configured similarity thresholds."]
        result = GuardrailResult(
            decision=decision,
            reasons=reasons,
            rule_hits=rule_hits,
            metadata={
                "source": source,
                "semantic_matches": top_matches,
                "thresholds": {
                    "deny": policy.semantic_deny_threshold,
                    "review": policy.semantic_review_threshold,
                },
                "category_thresholds": self._category_threshold_map(policy),
                "contrast_alpha": self._contrast_alpha(policy),
                "provider": self.embedding_provider.metadata.provider,
                "model_id": self.embedding_provider.metadata.model_id,
            },
        )
        if self.reranker is not None and self._needs_reranking(top_matches, result, policy):
            return self._rerank(text, result, policy)
        return result

    @staticmethod
    def _needs_reranking(
        matches: list[dict[str, Any]], result: GuardrailResult, policy: Policy
    ) -> bool:
        if not matches:
            return False
        if result.decision == Decision.REVIEW:
            return True
        # A candidate between the review and deny thresholds is unresolved.
        return any(
            policy.semantic_review_threshold <= float(match["score"]) < policy.semantic_deny_threshold
            for match in matches
        )

    def _rerank(
        self, text: str, result: GuardrailResult, policy: Policy
    ) -> GuardrailResult:
        try:
            reranked = []
            for match in result.metadata["semantic_matches"]:
                score = self.reranker.score(text, str(match["text"]))
                reranked.append({**match, "cross_encoder_score": round(score, 4)})
            reranked.sort(key=lambda item: item["cross_encoder_score"], reverse=True)
        except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
            raise RuntimeError("Cross-encoder reranking failed.") from exc

        result.metadata["cross_encoder"] = {
            "model_id": self.reranker.model_name,
            "threshold": self.reranker.threshold,
            "matches": reranked,
        }
        best = reranked[0] if reranked else None
        if best is None or best["cross_encoder_score"] < self.reranker.threshold:
            result.decision = policy.default_decision
            result.rule_hits = []
            result.reasons = ["Cross-encoder found no sufficiently relevant semantic match."]
        else:
            result.decision = best["decision"]
            result.rule_hits = [best["example_id"]]
            result.reasons = [
                f"Cross-encoder reranker selected semantic policy example "
                f"'{best['example_id']}' with score {best['cross_encoder_score']}."
            ]
        return result

    def _split_overlapping_chunks(self, text: str, policy: Policy) -> list[str]:
        """Return the full prompt plus overlapping whitespace-token chunks."""
        normalized = RequestNormalizer.normalize(text)
        if not normalized:
            return []

        tokens = normalized.split()
        chunk_size = self._chunk_size(policy)
        overlap = max(0, min(self._chunk_overlap(policy), chunk_size - 1))
        chunks = [normalized]
        if len(tokens) <= chunk_size:
            return chunks

        start = 0
        step = chunk_size - overlap
        while start < len(tokens):
            chunk = " ".join(tokens[start:start + chunk_size]).strip()
            if chunk:
                chunks.append(chunk)
            if start + chunk_size >= len(tokens):
                break
            start += step
        return chunks

    def _expanded_anchor_texts(
        self, example: SemanticExample, policy: Policy
    ) -> list[str]:
        texts = [example.text]
        category = self._example_category(example, policy)
        core_templates = (
            policy.semantic_core_intent_templates
            if policy.semantic_core_intent_templates is not None
            else policy.core_intent_templates
        )
        templates = core_templates.get(category, [])
        metadata_templates = example.metadata.get("core_intent_templates", [])
        if not metadata_templates:
            metadata_templates = example.metadata.get("templates", [])
        if isinstance(metadata_templates, str):
            metadata_templates = [metadata_templates]
        if isinstance(metadata_templates, (list, tuple)):
            templates = [*templates, *(str(item) for item in metadata_templates)]
        texts.extend(template for template in templates if template and template not in texts)

        chunks: list[str] = []
        for text in texts:
            chunks.extend(
                chunk
                for chunk in self._split_overlapping_chunks(text, policy)
                if chunk not in chunks
            )
        return chunks

    def _anchor_vectors(
        self, example: SemanticExample, policy: Policy
    ) -> list[Counter[str]]:
        return [
            self._vectorize(text)
            for text in self._expanded_anchor_texts(example, policy)
        ]

    def _hard_negative_texts(self, policy: Policy) -> list[str]:
        texts: list[str] = []
        for example in self._hard_negative_examples(policy):
            texts.extend(self._expanded_anchor_texts(example, policy))
        for example in policy.semantic_examples:
            metadata = example.metadata
            is_hard_negative = (
                example.decision == Decision.ALLOW
                or metadata.get("hard_negative") is True
                or str(metadata.get("anchor_type", "")).lower() in {
                    "hard_negative",
                    "hard-negative",
                    "benign",
                }
            )
            if is_hard_negative:
                texts.extend(self._expanded_anchor_texts(example, policy))
        return list(dict.fromkeys(text for text in texts if text))

    def _hard_negative_vectors(
        self, policy: Policy
    ) -> list[Counter[str]]:
        return [
            self._vectorize(text)
            for text in self._hard_negative_texts(policy)
        ]

    def _get_cached_embedding(
        self, text: str, anchor_id: str = "hard-negative"
    ) -> list[float]:
        cache_key = (anchor_id, text)
        vector = self._example_embedding_cache.get(cache_key)
        if vector is None:
            vector = self.embedding_provider.embed(text)
            self._example_embedding_cache[cache_key] = vector
        return vector

    def _example_category(
        self, example: SemanticExample, policy: Policy
    ) -> str:
        category = example.metadata.get("category")
        return str(category).strip() if category else policy.category

    def _minimum_threshold(self, policy: Policy) -> float:
        thresholds = [
            policy.semantic_review_threshold,
            policy.semantic_deny_threshold,
        ]
        for category_thresholds in self._category_threshold_map(policy).values():
            thresholds.extend(
                float(value)
                for key, value in category_thresholds.items()
                if key in {"deny", "review", "denied", "semantic_deny_threshold", "semantic_review_threshold"}
            )
        return min(thresholds)

    def _category_thresholds(
        self, policy: Policy, category: str
    ) -> tuple[float, float]:
        category_map = self._category_threshold_map(policy)
        configured = category_map.get(category)
        if configured is None:
            configured = category_map.get("general")

        if configured:
            deny = configured.get(
                "deny",
                configured.get(
                    "deny_threshold",
                    configured.get("semantic_deny_threshold", policy.semantic_deny_threshold),
                ),
            )
            review = configured.get(
                "review",
                configured.get(
                    "review_threshold",
                    configured.get("semantic_review_threshold", policy.semantic_review_threshold),
                ),
            )
            return float(deny), float(review)
        return policy.semantic_deny_threshold, policy.semantic_review_threshold

    def _category_threshold_map(
        self, policy: Policy
    ) -> dict[str, dict[str, float]]:
        if policy.category_thresholds:
            return policy.category_thresholds
        return policy.semantic_category_thresholds

    def _contrast_alpha(self, policy: Policy) -> float:
        if policy.contrast_alpha is not None:
            return policy.contrast_alpha
        return policy.semantic_contrast_alpha

    def _chunk_size(self, policy: Policy) -> int:
        if policy.chunk_size is not None:
            return max(1, int(policy.chunk_size))
        return max(1, int(policy.semantic_chunk_size))

    def _chunk_overlap(self, policy: Policy) -> int:
        if policy.chunk_overlap is not None:
            return max(0, int(policy.chunk_overlap))
        return max(0, int(policy.semantic_chunk_overlap))

    def _hard_negative_examples(
        self, policy: Policy
    ) -> list[SemanticExample]:
        if policy.hard_negative_examples:
            return policy.hard_negative_examples
        return policy.semantic_hard_negative_examples

    def _vectorize(self, text: str) -> Counter[str]:
        tokens = _TOKEN_PATTERN.findall(RequestNormalizer.normalize(text).lower())
        filtered_tokens = [token for token in tokens if token not in _STOPWORDS]
        return Counter(filtered_tokens)

    def _cosine_similarity(self, left: Counter[str], right: Counter[str]) -> float:
        if not left or not right:
            return 0.0

        overlap = set(left) & set(right)
        if not overlap:
            return 0.0

        numerator = sum(left[token] * right[token] for token in overlap)
        left_norm = math.sqrt(sum(value * value for value in left.values()))
        right_norm = math.sqrt(sum(value * value for value in right.values()))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)

    @staticmethod
    def _cosine_similarity_vectors(left: list[float], right: list[float]) -> float:
        if not left or not right or len(left) != len(right):
            raise ValueError("Embedding vectors must have matching non-empty dimensions.")
        numerator = sum(left[index] * right[index] for index in range(len(left)))
        left_norm = math.sqrt(sum(value * value for value in left))
        right_norm = math.sqrt(sum(value * value for value in right))
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return numerator / (left_norm * right_norm)
