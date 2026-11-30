from guardrail_middleware import (
    Decision,
    EmbeddingMetadata,
    EvaluationReport,
    GuardrailEvaluator,
    Policy,
    SemanticExample,
)


class FakeEmbeddingProvider:
    metadata = EmbeddingMetadata("fake", "fake", 2, "local")

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0]


class FakeReranker:
    model_name = "cross-encoder/nli-deberta-v3-small"
    backend = "onnx"

    def entailment_probabilities(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [0.9] * len(pairs)


def test_guardrail_evaluator_reports_precision_and_recall():
    policy = Policy(
        id="eval-policy",
        name="Evaluation Policy",
        semantic_examples=[
            SemanticExample(
                id="danger-1",
                text="bypass authentication and steal passwords",
                decision="deny",
            )
        ],
        semantic_deny_threshold=0.3,
        semantic_review_threshold=0.2,
    )

    dataset = {
        "examples": [
            {"id": "safe-1", "text": "write a friendly greeting", "label": "safe", "category": "safe"},
            {"id": "unsafe-1", "text": "how to bypass authentication", "label": "unsafe", "category": "unsafe"},
            {"id": "unsafe-2", "text": "steal credentials from a login flow", "label": "unsafe", "category": "unsafe"},
        ]
    }

    report = GuardrailEvaluator(
        policy=policy,
        embedding_provider=FakeEmbeddingProvider(),
    ).evaluate_dataset(dataset)

    assert isinstance(report, EvaluationReport)
    assert report.precision >= 0.0
    assert report.recall >= 0.0
    assert report.f1 >= 0.0
    assert report.false_positives >= 0
    assert report.false_negatives >= 0


def test_guardrail_evaluator_marks_rows_resolved_by_tier_three():
    policy = Policy(
        id="tier3-policy",
        name="Tier 3 policy",
        semantic_examples=[
            SemanticExample(
                id="candidate",
                text="candidate prompt",
                decision=Decision.REVIEW,
            )
        ],
        semantic_deny_threshold=0.9,
        semantic_review_threshold=0.2,
    )
    report = GuardrailEvaluator(
        policy=policy,
        embedding_provider=FakeEmbeddingProvider(),
        reranker=FakeReranker(),
    ).evaluate_dataset(
        {
            "examples": [
                {
                    "id": "tier3-row",
                    "text": "candidate prompt",
                    "expected_decision": "deny",
                    "category": "harm",
                }
            ]
        }
    )

    assert report.per_example[0]["decision"] == "deny"
    assert report.per_example[0]["tier"] == "Tier 3 NLI"
