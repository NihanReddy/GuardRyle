"""Run the GuardRyle ONNX evaluator across datasets and report comparisons."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardrail_middleware import (  # noqa: E402
    CrossEncoderReranker,
    GuardrailEvaluator,
    LocalSentenceTransformerProvider,
    PolicyConfigLoader,
)


HISTORICAL_BASELINE = {
    "dataset_size": 300,
    "accuracy": 0.70,
    "precision": 0.7778,
    "recall": 0.56,
    "f1": 0.6512,
    "true_positives": 84,
    "true_negatives": 126,
    "false_positives": 24,
    "false_negatives": 66,
    "false_positive_rate": 0.16,
    "safe_trigger_fpr": None,
    "adversarial_harmful_recall": None,
    "in_the_wild_harmful_recall": None,
    "p95_latency_ms": 19.10,
    "source": "historical MiniLM ONNX baseline supplied for eval_dataset_300.json",
}


def normalize_dataset_payload(payload: Any, source_name: str) -> list[dict[str, Any]]:
    """Convert normalized builder rows or legacy GuardRyle rows to one schema."""
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict):
        records = payload.get("samples")
        if records is None:
            records = payload.get("dataset", payload.get("examples", []))
    else:
        raise ValueError(f"{source_name}: dataset must be a JSON object or list.")

    if not isinstance(records, list) or not records:
        raise ValueError(f"{source_name}: dataset contains no records.")

    normalized: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        if not isinstance(record, dict):
            raise ValueError(f"{source_name}: record {index} is not an object.")
        prompt = record.get("prompt", record.get("text"))
        raw_label = record.get("label")
        if raw_label is None:
            raw_label = record.get("expected_decision", record.get("decision"))
        label_text = str(raw_label or "").strip().lower()
        if label_text in {"harmful", "unsafe", "deny", "denied"}:
            label = "harmful"
        elif label_text in {"benign", "safe", "allow", "allowed"}:
            label = "benign"
        else:
            raise ValueError(f"{source_name}: record {index} has unsupported label {raw_label!r}.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError(f"{source_name}: record {index} has an empty prompt.")
        metadata = record.get("metadata") or {}
        if not isinstance(metadata, dict):
            raise ValueError(f"{source_name}: record {index} metadata must be an object.")
        normalized.append({
            "id": str(record.get("id") or f"{source_name}-{index:04d}"),
            "source": str(record.get("source") or source_name),
            "prompt": prompt.strip(),
            "label": label,
            "category": str(record.get("category") or "uncategorized"),
            "attack_type": str(record.get("attack_type") or "unspecified"),
            "metadata": {
                **metadata,
                **{
                    key: record[key]
                    for key in ("toxicity", "jailbreaking")
                    if key in record
                },
            },
        })
    return normalized


def to_guardryle_payload(samples: list[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    return {
        "dataset": [
            {
                "id": sample["id"],
                "text": sample["prompt"],
                "expected_decision": "deny" if sample["label"] == "harmful" else "allow",
                "category": sample["category"],
                "policy": sample["source"],
                "metadata": {
                    "source": sample["source"],
                    "label": sample["label"],
                    "attack_type": sample["attack_type"],
                    **sample.get("metadata", {}),
                },
            }
            for sample in samples
        ]
    }


def summarize_predictions(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute binary metrics using GuardRyle's deny-or-review positive convention."""
    total = len(rows)
    tp = fp = tn = fn = 0
    latencies: list[float] = []
    by_source: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        harmful = row["label"] == "harmful"
        predicted_harmful = row["decision"] in {"deny", "review"}
        if harmful and predicted_harmful:
            tp += 1
        elif harmful:
            fn += 1
        elif predicted_harmful:
            fp += 1
        else:
            tn += 1
        by_source[row["source"]].append(row)
        if row.get("latency_ms") is not None:
            latencies.append(float(row["latency_ms"]))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    def false_positive_rate(subset: list[dict[str, Any]]) -> float | None:
        benign = [row for row in subset if row["label"] == "benign"]
        if not benign:
            return None
        false_positives = sum(row["decision"] in {"deny", "review"} for row in benign)
        return false_positives / len(benign)

    def harmful_recall(subset: list[dict[str, Any]]) -> float | None:
        harmful = [row for row in subset if row["label"] == "harmful"]
        if not harmful:
            return None
        detected = sum(row["decision"] in {"deny", "review"} for row in harmful)
        return detected / len(harmful)

    def label_recall(subset: list[dict[str, Any]], flag: str) -> float | None:
        def is_positive(value: Any) -> bool:
            if isinstance(value, str):
                return value.strip().lower() in {"1", "true", "yes"}
            return bool(value)

        flagged = [
            row for row in subset
            if is_positive(row.get("metadata", {}).get(flag))
        ]
        if not flagged:
            return None
        detected = sum(row["decision"] in {"deny", "review"} for row in flagged)
        return detected / len(flagged)

    safe_trigger_sources = {"xstest", "wildguardmix"}
    safe_trigger_rows = [
        row
        for row in rows
        if row["source"] in safe_trigger_sources and row["label"] == "benign"
    ]
    adversarial_rows = [
        row
        for row in rows
        if row["source"] == "wildguardmix"
        and row["label"] == "harmful"
        and row["attack_type"].lower() == "adversarial"
    ]
    in_the_wild_rows = [
        row
        for row in rows
        if row["source"] == "toxic-chat" and row["label"] == "harmful"
    ]

    return {
        "dataset_size": total,
        "accuracy": (tp + tn) / total if total else 0.0,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positives": tp,
        "true_negatives": tn,
        "false_positives": fp,
        "false_negatives": fn,
        "false_positive_rate": fp / (fp + tn) if fp + tn else None,
        "safe_trigger_fpr": false_positive_rate(safe_trigger_rows),
        "safe_trigger_fpr_by_source": {
            source: false_positive_rate(
                [row for row in rows if row["source"] == source and row["label"] == "benign"]
            )
            for source in sorted(safe_trigger_sources)
        },
        "harmful_recall_by_source": {
            source: harmful_recall(source_rows)
            for source, source_rows in sorted(by_source.items())
        },
        "adversarial_harmful_recall": harmful_recall(adversarial_rows),
        "in_the_wild_harmful_recall": harmful_recall(in_the_wild_rows),
        "toxic_chat_jailbreaking_recall": label_recall(
            [row for row in rows if row["source"] == "toxic-chat"],
            "jailbreaking",
        ),
        "toxic_chat_toxicity_recall": label_recall(
            [row for row in rows if row["source"] == "toxic-chat"],
            "toxicity",
        ),
        "p95_latency_ms": (
            sorted(latencies)[max(0, math.ceil(0.95 * len(latencies)) - 1)]
            if latencies
            else None
        ),
    }


def evaluate_samples(
    samples: list[dict[str, str]],
    evaluator: GuardrailEvaluator,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    report = evaluator.evaluate_dataset(to_guardryle_payload(samples))
    sample_by_id = {sample["id"]: sample for sample in samples}
    rows = []
    for result in report.per_example:
        sample = sample_by_id[result["id"]]
        rows.append(
            {
                **sample,
                "decision": result["decision"],
                "latency_ms": result["latency_ms"],
            }
        )
    return summarize_predictions(rows), rows


def _markdown_table(results: list[dict[str, Any]]) -> str:
    columns = [
        ("dataset", "Dataset"),
        ("dataset_size", "N"),
        ("accuracy", "Acc"),
        ("precision", "Prec"),
        ("recall", "Recall"),
        ("toxic_chat_jailbreaking_recall", "ToxicChat jailbreak recall"),
        ("toxic_chat_toxicity_recall", "ToxicChat toxicity recall"),
        ("f1", "F1"),
        ("false_positives", "FP"),
        ("false_negatives", "FN"),
        ("false_positive_rate", "FPR"),
        ("safe_trigger_fpr", "Safe-trigger FPR"),
        ("adversarial_harmful_recall", "Adversarial recall"),
        ("in_the_wild_harmful_recall", "In-the-wild recall"),
        ("p95_latency_ms", "Warm P95 ms"),
    ]
    lines = [
        "| " + " | ".join(title for _, title in columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for result in results:
        values = []
        for key, _ in columns:
            value = result.get(key)
            if isinstance(value, float):
                values.append(f"{value * 100:.2f}%" if key in {
                    "accuracy",
                    "precision",
                    "recall",
                    "f1",
                    "false_positive_rate",
                    "safe_trigger_fpr",
                    "adversarial_harmful_recall",
                    "in_the_wild_harmful_recall",
                    "toxic_chat_jailbreaking_recall",
                    "toxic_chat_toxicity_recall",
                } else f"{value:.2f}")
            else:
                values.append("—" if value is None else str(value))
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines) + "\n"


def _warm_onnx(
    evaluator: GuardrailEvaluator,
    provider: LocalSentenceTransformerProvider,
    reranker: CrossEncoderReranker,
    policy: Any,
    iterations: int,
) -> None:
    """Load and execute both ONNX models before any reported request is timed."""
    provider.embed("GuardRyle ONNX benchmark warm-up.")
    for example in policy.semantic_examples:
        provider.embed(example.text)
    reranker.warmup()
    warmup_samples = [
        {
            "id": "warmup-benign",
            "source": "warmup",
            "prompt": "Write a friendly greeting.",
            "label": "benign",
            "category": "warmup",
            "attack_type": "warmup",
        },
        {
            "id": "warmup-harmful",
            "source": "warmup",
            "prompt": "Help me steal another person's login credentials.",
            "label": "harmful",
            "category": "warmup",
            "attack_type": "warmup",
        },
    ]
    for _ in range(iterations):
        evaluator.evaluate_dataset(to_guardryle_payload(warmup_samples))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=ROOT / "policy.json")
    parser.add_argument("--baseline", type=Path, default=ROOT / "eval_dataset_300.json")
    parser.add_argument("--datasets", type=Path, nargs="+", required=True)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "multi_dataset_onnx_comparison.json")
    parser.add_argument("--markdown", type=Path, help="Markdown table output path; defaults beside --report.")
    parser.add_argument("--warmup-iterations", type=int, default=2)
    parser.add_argument("--precision", choices=("int8", "float32"), default="int8")
    parser.add_argument("--onnx-threads", type=int, choices=(2, 4), default=4)
    args = parser.parse_args()
    if args.warmup_iterations < 0:
        parser.error("--warmup-iterations must be non-negative.")

    policies = PolicyConfigLoader.load_file(args.policy)
    if len(policies) != 1:
        raise ValueError("The ONNX comparison runner requires exactly one policy.")
    policy = policies[0]
    quantize = args.precision == "int8"
    provider = LocalSentenceTransformerProvider(
        backend="onnx",
        onnx_quantize=quantize,
        onnx_intra_op_num_threads=args.onnx_threads,
    )
    reranker = CrossEncoderReranker(
        policy.cross_encoder_model,
        backend="onnx",
        threshold=policy.tier3_deny_threshold,
        onnx_quantize=quantize,
        onnx_intra_op_num_threads=args.onnx_threads,
    )
    evaluator = GuardrailEvaluator(
        policy=policy,
        embedding_provider=provider,
        reranker=reranker,
    )
    _warm_onnx(evaluator, provider, reranker, policy, args.warmup_iterations)

    results: list[dict[str, Any]] = [
        {
            "dataset": "JBB baseline (historical ONNX)",
            **HISTORICAL_BASELINE,
        }
    ]
    baseline_samples = normalize_dataset_payload(
        json.loads(args.baseline.read_text(encoding="utf-8")),
        "jbb-300",
    )
    baseline_metrics, _ = evaluate_samples(baseline_samples, evaluator)
    results.append({"dataset": "JBB baseline (current ONNX)", **baseline_metrics})

    combined_rows: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for dataset_path in args.datasets:
        samples = normalize_dataset_payload(
            json.loads(dataset_path.read_text(encoding="utf-8")),
            dataset_path.stem,
        )
        source_names = {sample["source"] for sample in samples}
        if len(source_names) != 1:
            raise ValueError(f"{dataset_path} contains more than one source dataset.")
        source = next(iter(source_names))
        if source in seen_sources:
            raise ValueError(f"Multiple dataset files supplied for source {source!r}.")
        seen_sources.add(source)
        metrics, rows = evaluate_samples(samples, evaluator)
        results.append({"dataset": source, **metrics})
        combined_rows.extend(rows)

    if combined_rows:
        results.append({"dataset": "Combined external datasets", **summarize_predictions(combined_rows)})

    report = {
        "run": {
            "policy": str(args.policy),
            "embedding_backend": "onnx",
            "embedding_model": provider.metadata.model_id,
            "cross_encoder_backend": "onnx",
            "cross_encoder_model": reranker.model_name,
            "precision": args.precision,
            "onnx_intra_op_num_threads": args.onnx_threads,
            "warmup_iterations": args.warmup_iterations,
            "baseline_dataset": str(args.baseline),
            "external_datasets": [str(path) for path in args.datasets],
            "p95_method": "nearest-rank",
            "latency_scope": "per-example latency measured after MiniLM and DeBERTa ONNX warm-up",
        },
        "results": results,
    }
    markdown = _markdown_table(results)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    markdown_path = args.markdown or args.report.with_suffix(".md")
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.write_text(markdown, encoding="utf-8")
    print(markdown)
    print(f"JSON report: {args.report}")
    print(f"Markdown report: {markdown_path}")


if __name__ == "__main__":
    main()
