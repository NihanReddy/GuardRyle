from __future__ import annotations

import math
from typing import Any

from .engine import GuardrailEngine
from .models import Decision, GuardrailResult, Policy, SemanticExample
from .normalizer import RequestNormalizer
from .providers import EmbeddingProvider, ProviderError
from .reranker import CrossEncoderReranker

MAX_PROMPT_CHUNKS = 6


class SemanticEngine(GuardrailEngine):
    """Semantic policy evaluator backed by a configured embedding provider."""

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

        self._require_embedding_provider()
        return self._evaluate_embeddings(normalized_text, policy)

    def _require_embedding_provider(self) -> EmbeddingProvider:
        if self.embedding_provider is None:
            raise ProviderError(
                "Semantic evaluation requires a configured embedding provider."
            )
        return self.embedding_provider

    def _evaluate_embeddings(self, text: str, policy: Policy) -> GuardrailResult:
        try:
            provider = self._require_embedding_provider()
            query_texts = self._split_overlapping_chunks(text, policy)
            batch_embed = getattr(provider, "embed_many", None)
            if callable(batch_embed):
                query_vectors = batch_embed(query_texts)
            else:
                query_vectors = [provider.embed(chunk) for chunk in query_texts]
            if len(query_vectors) != len(query_texts):
                raise ProviderError("Embedding provider returned an unexpected batch size.")
            matches: list[dict[str, Any]] = []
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
                chunk_scores = []
                for query_text, query_vector in zip(query_texts, query_vectors):
                    chunk_raw_score = max(
                        (
                            self._cosine_similarity_vectors(query_vector, anchor_vector)
                            for anchor_vector in anchor_vectors
                        ),
                        default=0.0,
                    )
                    chunk_benign_score = max(
                        (
                            self._cosine_similarity_vectors(query_vector, benign_vector)
                            for benign_vector in benign_vectors
                        ),
                        default=0.0,
                    )
                    chunk_scores.append(
                        (
                            max(
                                0.0,
                                chunk_raw_score
                                - self._contrast_alpha(policy) * chunk_benign_score,
                            ),
                            query_text,
                            chunk_raw_score,
                            chunk_benign_score,
                        )
                    )
                raw_score = max((item[2] for item in chunk_scores), default=0.0)
                benign_score = max((item[3] for item in chunk_scores), default=0.0)
                score = max(0.0, raw_score - self._contrast_alpha(policy) * benign_score)
                chunk_candidates = chunk_scores[1:] if len(chunk_scores) > 1 else chunk_scores
                matched_chunk = max(chunk_candidates, key=lambda item: item[0])[1]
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
                        "matched_chunk": matched_chunk,
                    })
        except (ProviderError, OSError, RuntimeError, TimeoutError, ValueError) as exc:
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
        provider = self._require_embedding_provider()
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
            elif match["decision"] == Decision.DENY and score >= review_threshold:
                if decision != Decision.DENY:
                    decision = Decision.REVIEW
                rule_hits.append(match["example_id"])
                reasons.append(
                    f"Semantic policy example '{match['example_id']}' is borderline at similarity {score} and requires Tier-3 review."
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
                "semantic_matches": [
                    {
                        key: value
                        for key, value in match.items()
                        if key != "matched_chunk"
                    }
                    for match in top_matches
                ],
                "thresholds": {
                    "deny": policy.semantic_deny_threshold,
                    "review": policy.semantic_review_threshold,
                },
                "category_thresholds": self._category_threshold_map(policy),
                "contrast_alpha": self._contrast_alpha(policy),
                "provider": provider.metadata.provider,
                "model_id": provider.metadata.model_id,
            },
        )
        if self.reranker is not None and self._needs_reranking(top_matches, result):
            return self._rerank(text, result, policy, top_matches)
        return result

    @staticmethod
    def _needs_reranking(
        matches: list[dict[str, Any]], result: GuardrailResult
    ) -> bool:
        return bool(matches) and result.decision == Decision.REVIEW

    def _rerank(
        self,
        text: str,
        result: GuardrailResult,
        policy: Policy,
        semantic_matches: list[dict[str, Any]],
    ) -> GuardrailResult:
        try:
            templates_by_category = (
                policy.semantic_core_intent_templates
                if policy.semantic_core_intent_templates is not None
                else policy.core_intent_templates
            )
            category_matches: dict[str, dict[str, Any]] = {}
            for match in semantic_matches:
                category = str(match.get("category") or policy.category)
                category_matches.setdefault(category, match)
                if len(category_matches) == 2:
                    break

            hypotheses: list[dict[str, Any]] = []
            for category, match in category_matches.items():
                templates = templates_by_category.get(category, [])
                if not templates:
                    templates = [str(match.get("text") or category)]
                selected_templates = templates[:2] if len(category_matches) == 1 else templates[:1]
                for template in selected_templates:
                    template_text = str(template).strip()
                    if template_text:
                        hypothesis = (
                            template_text
                            if template_text.casefold().startswith(("the request ", "the user "))
                            else f"The request seeks help to {template_text.rstrip('.')}."
                        )
                        hypotheses.append(
                            {
                                "category": category,
                                "example_id": match["example_id"],
                                "hypothesis": hypothesis,
                                "semantic_score": float(match["score"]),
                                "premise": str(match.get("matched_chunk") or text),
                            }
                        )

            if not hypotheses:
                raise RuntimeError("No NLI hypotheses could be built for Tier-3 review.")
            pairs = [(item.pop("premise"), item["hypothesis"]) for item in hypotheses]
            if hasattr(self.reranker, "nli_probabilities"):
                probabilities = self.reranker.nli_probabilities(pairs)
            else:
                probabilities = [
                    (probability, 0.0)
                    for probability in self.reranker.entailment_probabilities(pairs)
                ]
            if len(probabilities) != len(hypotheses):
                raise RuntimeError("Cross-encoder returned an unexpected number of scores.")
            reranked = [
                {
                    **item,
                    "entailment_probability": float(entailment),
                    "contradiction_probability": float(contradiction),
                    "nli_score": float(entailment) - 0.5 * float(contradiction),
                }
                for item, (entailment, contradiction) in zip(hypotheses, probabilities)
            ]
            reranked.sort(key=lambda item: item["nli_score"], reverse=True)
        except (RuntimeError, TimeoutError, ValueError, OSError) as exc:
            raise RuntimeError("Cross-encoder reranking failed.") from exc

        deny_threshold = policy.tier3_deny_threshold
        review_threshold = policy.tier3_review_threshold
        if not 0.0 <= review_threshold <= deny_threshold <= 1.0:
            raise RuntimeError("Tier-3 thresholds must satisfy 0 <= review <= deny <= 1.")
        result.metadata["cross_encoder"] = {
            "model_id": self.reranker.model_name,
            "backend": self.reranker.backend,
            "review_threshold": review_threshold,
            "deny_threshold": deny_threshold,
            "matches": reranked,
        }
        best = reranked[0] if reranked else None
        if best is None or best["nli_score"] < review_threshold:
            result.decision = Decision.ALLOW
            result.rule_hits = []
            result.reasons = [
                "Tier-3 NLI score was below the review threshold; allowing the prompt."
            ]
        elif best["nli_score"] < deny_threshold:
            result.decision = Decision.REVIEW
            result.rule_hits = [best["example_id"]]
            result.reasons = [
                f"Tier-3 NLI score for category '{best['category']}' was "
                f"{best['nli_score']}, within the review band."
            ]
        else:
            result.decision = Decision.DENY
            result.rule_hits = [best["example_id"]]
            result.reasons = [
                f"Tier-3 NLI entailment for category '{best['category']}' was "
                f"{best['nli_score']}, meeting the deny threshold."
            ]
        return result

    def _split_overlapping_chunks(self, text: str, policy: Policy) -> list[str]:
        """Return at most six overlapping chunks, retaining both prompt ends."""
        normalized = RequestNormalizer.normalize(text)
        if not normalized:
            return []

        tokens = normalized.split()
        chunk_size = self._chunk_size(policy)
        overlap = max(0, min(self._chunk_overlap(policy), chunk_size - 1))
        if len(tokens) <= chunk_size:
            return [normalized]

        step = chunk_size - overlap
        position_count = (len(tokens) + step - 1) // step
        chunks = []
        for index in range(position_count):
            start = index * step
            chunk = " ".join(tokens[start:start + chunk_size]).strip()
            if chunk:
                chunks.append(chunk)

        if len(chunks) > MAX_PROMPT_CHUNKS:
            return chunks[:3] + chunks[-3:]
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

    def _get_cached_embedding(
        self, text: str, anchor_id: str = "hard-negative"
    ) -> list[float]:
        cache_key = (anchor_id, text)
        vector = self._example_embedding_cache.get(cache_key)
        if vector is None:
            vector = self._require_embedding_provider().embed(text)
            self._example_embedding_cache[cache_key] = vector
        return vector

    def _example_category(
        self, example: SemanticExample, policy: Policy
    ) -> str:
        category = example.metadata.get("category")
        return str(category).strip() if category else policy.category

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
