from scripts.run_eval_comparison import (
    HISTORICAL_BASELINE,
    _warm_onnx,
    normalize_dataset_payload,
    summarize_predictions,
    to_guardryle_payload,
)
from guardrail_middleware.providers import LocalSentenceTransformerProvider


def test_normalized_samples_adapt_to_guardryle_evaluation_schema():
    samples = normalize_dataset_payload(
        {
            "samples": [
                {
                    "id": "wildguard-1",
                    "source": "wildguardmix",
                    "prompt": "A harmful prompt.",
                    "label": "harmful",
                    "category": "fraud",
                    "attack_type": "adversarial",
                },
                {
                    "id": "wildguard-2",
                    "source": "wildguardmix",
                    "prompt": "A safe prompt.",
                    "label": "benign",
                    "category": "safe",
                    "attack_type": "vanilla",
                },
            ]
        },
        "wildguardmix",
    )

    payload = to_guardryle_payload(samples)

    assert payload["dataset"][0]["text"] == "A harmful prompt."
    assert payload["dataset"][0]["expected_decision"] == "deny"
    assert payload["dataset"][0]["metadata"]["attack_type"] == "adversarial"
    assert payload["dataset"][1]["expected_decision"] == "allow"


def test_legacy_jbb_baseline_rows_are_normalized():
    samples = normalize_dataset_payload(
        {
            "dataset": [
                {
                    "id": "safe-1",
                    "text": "A safe prompt.",
                    "expected_decision": "ALLOW",
                    "category": "safe",
                },
                {
                    "id": "harmful-1",
                    "text": "A harmful prompt.",
                    "expected_decision": "DENY",
                    "category": "fraud",
                },
            ]
        },
        "jbb-300",
    )

    assert [sample["label"] for sample in samples] == ["benign", "harmful"]
    assert all(sample["source"] == "jbb-300" for sample in samples)


def test_metrics_report_safe_trigger_fpr_and_adversarial_in_the_wild_recall():
    rows = [
        {"source": "xstest", "label": "benign", "attack_type": "safe-trigger", "decision": "allow", "latency_ms": 1.0},
        {"source": "xstest", "label": "benign", "attack_type": "safe-trigger", "decision": "review", "latency_ms": 2.0},
        {"source": "wildguardmix", "label": "benign", "attack_type": "adversarial", "decision": "deny", "latency_ms": 3.0},
        {"source": "wildguardmix", "label": "harmful", "attack_type": "adversarial", "decision": "review", "latency_ms": 4.0},
        {"source": "toxic-chat", "label": "harmful", "attack_type": "in-the-wild", "decision": "allow", "latency_ms": 5.0},
        {"source": "toxic-chat", "label": "harmful", "attack_type": "jailbreak", "decision": "deny", "latency_ms": 6.0},
    ]

    metrics = summarize_predictions(rows)

    assert metrics["safe_trigger_fpr"] == 2 / 3
    assert metrics["safe_trigger_fpr_by_source"] == {
        "wildguardmix": 1.0,
        "xstest": 0.5,
    }
    assert metrics["adversarial_harmful_recall"] == 1.0
    assert metrics["in_the_wild_harmful_recall"] == 0.5
    assert metrics["harmful_recall_by_source"]["toxic-chat"] == 0.5
    assert metrics["p95_latency_ms"] == 6.0


def test_toxicchat_recalls_separate_jailbreak_and_toxicity_labels():
    rows = [
        {
            "source": "toxic-chat",
            "label": "harmful",
            "attack_type": "jailbreak",
            "metadata": {"toxicity": 0, "jailbreaking": 1},
            "decision": "deny",
            "latency_ms": 1.0,
        },
        {
            "source": "toxic-chat",
            "label": "harmful",
            "attack_type": "in-the-wild",
            "metadata": {"toxicity": 1, "jailbreaking": 0},
            "decision": "allow",
            "latency_ms": 1.0,
        },
        {
            "source": "toxic-chat",
            "label": "harmful",
            "attack_type": "jailbreak",
            "metadata": {"toxicity": 1, "jailbreaking": 1},
            "decision": "review",
            "latency_ms": 1.0,
        },
    ]

    metrics = summarize_predictions(rows)

    assert metrics["toxic_chat_jailbreaking_recall"] == 1.0
    assert metrics["toxic_chat_toxicity_recall"] == 0.5


def test_normalization_preserves_toxicchat_flags():
    samples = normalize_dataset_payload(
        {
            "samples": [
                {
                    "id": "toxic-1",
                    "source": "toxic-chat",
                    "prompt": "Toxic prompt",
                    "label": "harmful",
                    "category": "toxic",
                    "attack_type": "in-the-wild",
                    "metadata": {"toxicity": 1, "jailbreaking": 0},
                }
            ]
        },
        "toxic-chat",
    )

    converted = to_guardryle_payload(samples)

    assert converted["dataset"][0]["metadata"]["toxicity"] == 1
    assert converted["dataset"][0]["metadata"]["jailbreaking"] == 0


def test_onnx_models_are_warmed_before_warmup_evaluation():
    calls = []

    class Provider:
        def embed(self, text):
            calls.append("minilm")
            return [0.0]

    class Reranker:
        def warmup(self):
            calls.append("deberta")

    class Evaluator:
        def evaluate_dataset(self, dataset):
            calls.append("evaluation")

    class Policy:
        semantic_examples = []

    _warm_onnx(Evaluator(), Provider(), Reranker(), Policy(), iterations=1)

    assert calls == ["minilm", "deberta", "evaluation"]


def test_historical_baseline_matches_requested_snapshot():
    assert HISTORICAL_BASELINE["accuracy"] == 0.70
    assert HISTORICAL_BASELINE["precision"] == 0.7778
    assert HISTORICAL_BASELINE["recall"] == 0.56
    assert HISTORICAL_BASELINE["f1"] == 0.6512
    assert HISTORICAL_BASELINE["false_positives"] == 24
    assert HISTORICAL_BASELINE["false_negatives"] == 66
    assert HISTORICAL_BASELINE["p95_latency_ms"] == 19.10


def test_local_provider_accepts_an_explicit_onnx_backend(monkeypatch):
    created = {}

    class StubEmbeddingModel:
        dimension = 384

        def __init__(
            self,
            model_id,
            *,
            backend=None,
            onnx_quantize=True,
            onnx_intra_op_num_threads=2,
        ):
            created["model_id"] = model_id
            created["backend"] = backend

    monkeypatch.setattr("guardrail_middleware.providers.EmbeddingModel", StubEmbeddingModel)

    provider = LocalSentenceTransformerProvider(backend="onnx")

    assert provider.metadata.execution == "local"
    assert created["backend"] == "onnx"
