"""Sweep GuardRyle's Tier-2 and Tier-3 thresholds on calibration datasets."""

from __future__ import annotations

import argparse
import itertools
import json
import sys
from dataclasses import replace
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardrail_middleware import (  # noqa: E402
    CrossEncoderReranker,
    GuardrailEvaluator,
    LocalSentenceTransformerProvider,
    Policy,
    PolicyConfigLoader,
)
from scripts.run_eval_comparison import (  # noqa: E402
    _warm_onnx,
    evaluate_samples,
    normalize_dataset_payload,
    summarize_predictions,
)


def _threshold_pairs(
    review_values: list[float],
    deny_values: list[float],
    name: str,
) -> list[tuple[float, float]]:
    values = review_values + deny_values
    if any(not 0.0 <= value <= 1.0 for value in values):
        raise ValueError(f"{name} thresholds must be between 0 and 1.")
    pairs = sorted(
        {
            (review, deny)
            for review in review_values
            for deny in deny_values
            if review < deny
        }
    )
    if not pairs:
        raise ValueError(f"{name} sweep must include at least one review < deny pair.")
    return pairs


def _load_samples(path: Path, expected_source: str) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if expected_source == "toxic-chat":
        split = payload.get("split") if isinstance(payload, dict) else None
        if split not in {"train", "validation"}:
            raise ValueError(
                f"{path}: ToxicChat calibration requires split='train' or "
                "'validation'; the test split is reserved for final evaluation."
            )

    samples = normalize_dataset_payload(payload, expected_source)
    if any(sample["source"] != expected_source for sample in samples):
        raise ValueError(f"{path}: expected dataset source {expected_source!r}.")
    return samples


def _policy_at_thresholds(
    policy: Policy,
    *,
    tier2_review: float,
    tier2_deny: float,
    tier3_review: float,
    tier3_deny: float,
) -> Policy:
    categories = (
        set(policy.semantic_category_thresholds)
        | set(policy.category_thresholds or {})
        | {str(example.metadata.get("category") or policy.category) for example in policy.semantic_examples}
    )
    category_thresholds = {
        category: {"review": tier2_review, "deny": tier2_deny}
        for category in categories
    }
    return replace(
        policy,
        semantic_review_threshold=tier2_review,
        semantic_deny_threshold=tier2_deny,
        semantic_category_thresholds=category_thresholds,
        category_thresholds=category_thresholds,
        tier3_review_threshold=tier3_review,
        tier3_deny_threshold=tier3_deny,
    )


def _source_fpr(rows: list[dict[str, Any]], source: str) -> float | None:
    benign = [
        row for row in rows
        if row["source"] == source and row["label"] == "benign"
    ]
    if not benign:
        return None
    false_positives = sum(row["decision"] in {"deny", "review"} for row in benign)
    return false_positives / len(benign)


def _markdown_report(report: dict[str, Any]) -> str:
    best = report["best_operating_point"]
    lines = [
        "# GuardRyle Tier Threshold Calibration",
        "",
        f"- Backend: ONNX QInt8, {report['run']['onnx_intra_op_num_threads']} threads",
        "- ToxicChat calibration split: " + ", ".join(report["run"]["toxic_chat_splits"]),
        "- FPR ceiling: 5% independently on XSTest and ToxicChat",
        f"- Warm P95 latency ceiling: {report['run']['max_p95_latency_ms']:.0f} ms",
        "",
    ]
    if best is None:
        lines.extend(
            [
                "No operating point met both FPR and latency constraints.",
                "",
            ]
        )
    else:
        lines.extend(
            [
                "## Best feasible operating point",
                "",
                "| Tier-2 review | Tier-2 deny | Tier-3 review | Tier-3 deny | Combined recall | XSTest FPR | ToxicChat FPR | Warm P95 ms |",
                "|---:|---:|---:|---:|---:|---:|---:|---:|",
                "| "
                + " | ".join(
                    [
                        f"{best['tier2_review_threshold']:.2f}",
                        f"{best['tier2_deny_threshold']:.2f}",
                        f"{best['tier3_review_threshold']:.2f}",
                        f"{best['tier3_deny_threshold']:.2f}",
                        f"{best['combined']['recall']:.2%}",
                        f"{best['xstest_fpr']:.2%}",
                        f"{best['toxic_chat_fpr']:.2%}",
                        f"{best['combined']['p95_latency_ms']:.2f}",
                    ]
                )
                + " |",
                "",
            ]
        )
    lines.extend(
        [
            "## Sweep results",
            "",
            "| T2 review | T2 deny | T3 review | T3 deny | Recall | XSTest FPR | ToxicChat FPR | P95 ms | Feasible |",
            "|---:|---:|---:|---:|---:|---:|---:|---:|:---:|",
        ]
    )
    for item in report["results"]:
        lines.append(
            "| "
            + " | ".join(
                [
                    f"{item['tier2_review_threshold']:.2f}",
                    f"{item['tier2_deny_threshold']:.2f}",
                    f"{item['tier3_review_threshold']:.2f}",
                    f"{item['tier3_deny_threshold']:.2f}",
                    f"{item['combined']['recall']:.2%}",
                    f"{item['xstest_fpr']:.2%}",
                    f"{item['toxic_chat_fpr']:.2%}",
                    f"{item['combined']['p95_latency_ms']:.2f}",
                    "yes" if item["feasible"] else "no",
                ]
            )
            + " |"
        )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=ROOT / "policy.json")
    parser.add_argument("--jbb", type=Path, required=True)
    parser.add_argument("--toxic-chat", type=Path, required=True)
    parser.add_argument("--xstest", type=Path, required=True)
    parser.add_argument("--report", type=Path, default=ROOT / "reports" / "tier_threshold_calibration.json")
    parser.add_argument("--markdown", type=Path)
    parser.add_argument("--fpr-limit", type=float, default=0.05)
    parser.add_argument("--max-p95-ms", type=float, default=125.0)
    parser.add_argument("--onnx-threads", type=int, default=4)
    parser.add_argument("--warmup-iterations", type=int, default=2)
    parser.add_argument(
        "--tier2-review",
        type=float,
        nargs="+",
        default=[0.40, 0.48, 0.55],
        help="Tier-2 review threshold candidates.",
    )
    parser.add_argument(
        "--tier2-deny",
        type=float,
        nargs="+",
        default=[0.55, 0.60, 0.65],
        help="Tier-2 deny threshold candidates.",
    )
    parser.add_argument(
        "--tier3-review",
        type=float,
        nargs="+",
        default=[0.35, 0.45, 0.55],
        help="Tier-3 NLI score review threshold candidates.",
    )
    parser.add_argument(
        "--tier3-deny",
        type=float,
        nargs="+",
        default=[0.65, 0.80, 0.90],
        help="Tier-3 NLI score deny threshold candidates.",
    )
    args = parser.parse_args()
    if not 0.0 < args.fpr_limit <= 1.0:
        parser.error("--fpr-limit must be greater than 0 and at most 1.")
    if args.max_p95_ms <= 0 or args.onnx_threads <= 0 or args.warmup_iterations < 0:
        parser.error("Latency, ONNX thread, and warm-up values must be valid positive values.")

    tier2_pairs = _threshold_pairs(args.tier2_review, args.tier2_deny, "Tier-2")
    tier3_pairs = _threshold_pairs(args.tier3_review, args.tier3_deny, "Tier-3")
    samples_by_source = {
        "jbb": _load_samples(args.jbb, "jbb-300"),
        "toxic-chat": _load_samples(args.toxic_chat, "toxic-chat"),
        "xstest": _load_samples(args.xstest, "xstest"),
    }
    toxic_payload = json.loads(args.toxic_chat.read_text(encoding="utf-8"))

    policies = PolicyConfigLoader.load_file(args.policy)
    if len(policies) != 1:
        raise ValueError("The calibrator requires exactly one policy.")
    policy = policies[0]
    provider = LocalSentenceTransformerProvider(
        backend="onnx",
        onnx_quantize=True,
        onnx_intra_op_num_threads=args.onnx_threads,
    )
    reranker = CrossEncoderReranker(
        policy.cross_encoder_model,
        backend="onnx",
        threshold=policy.tier3_deny_threshold,
        onnx_quantize=True,
        onnx_intra_op_num_threads=args.onnx_threads,
    )
    warm_evaluator = GuardrailEvaluator(
        policy=policy,
        embedding_provider=provider,
        reranker=reranker,
    )
    _warm_onnx(
        warm_evaluator,
        provider,
        reranker,
        policy,
        args.warmup_iterations,
    )

    results: list[dict[str, Any]] = []
    for (tier2_review, tier2_deny), (tier3_review, tier3_deny) in itertools.product(
        tier2_pairs,
        tier3_pairs,
    ):
        candidate = _policy_at_thresholds(
            policy,
            tier2_review=tier2_review,
            tier2_deny=tier2_deny,
            tier3_review=tier3_review,
            tier3_deny=tier3_deny,
        )
        evaluator = GuardrailEvaluator(
            policy=candidate,
            embedding_provider=provider,
            reranker=reranker,
        )
        per_source: dict[str, dict[str, Any]] = {}
        all_rows: list[dict[str, Any]] = []
        for source, samples in samples_by_source.items():
            metrics, rows = evaluate_samples(samples, evaluator)
            per_source[source] = metrics
            all_rows.extend(rows)

        combined = summarize_predictions(all_rows)
        xstest_fpr = _source_fpr(all_rows, "xstest")
        toxic_chat_fpr = _source_fpr(all_rows, "toxic-chat")
        fpr_feasible = (
            xstest_fpr is not None
            and toxic_chat_fpr is not None
            and xstest_fpr <= args.fpr_limit
            and toxic_chat_fpr <= args.fpr_limit
        )
        latency_feasible = combined["p95_latency_ms"] <= args.max_p95_ms
        results.append(
            {
                "tier2_review_threshold": tier2_review,
                "tier2_deny_threshold": tier2_deny,
                "tier3_review_threshold": tier3_review,
                "tier3_deny_threshold": tier3_deny,
                "combined": combined,
                "xstest_fpr": xstest_fpr,
                "toxic_chat_fpr": toxic_chat_fpr,
                "fpr_feasible": fpr_feasible,
                "latency_feasible": latency_feasible,
                "feasible": fpr_feasible and latency_feasible,
                "by_source": per_source,
            }
        )

    best_fpr_only = max(
        (item for item in results if item["fpr_feasible"]),
        key=lambda item: (
            item["combined"]["recall"],
            item["combined"]["f1"],
            -max(item["xstest_fpr"], item["toxic_chat_fpr"]),
        ),
        default=None,
    )
    best_feasible = max(
        (item for item in results if item["feasible"]),
        key=lambda item: (
            item["combined"]["recall"],
            item["combined"]["f1"],
            -max(item["xstest_fpr"], item["toxic_chat_fpr"]),
            -item["combined"]["p95_latency_ms"],
        ),
        default=None,
    )
    results.sort(
        key=lambda item: (
            item["feasible"],
            item["fpr_feasible"],
            item["combined"]["recall"],
            item["combined"]["f1"],
        ),
        reverse=True,
    )
    output = {
        "run": {
            "policy": str(args.policy),
            "embedding_model": provider.metadata.model_id,
            "cross_encoder_model": reranker.model_name,
            "precision": "int8",
            "onnx_intra_op_num_threads": args.onnx_threads,
            "warmup_iterations": args.warmup_iterations,
            "jbb_dataset": str(args.jbb),
            "toxic_chat_dataset": str(args.toxic_chat),
            "toxic_chat_splits": [toxic_payload["split"]],
            "xstest_dataset": str(args.xstest),
            "fpr_limit": args.fpr_limit,
            "max_p95_latency_ms": args.max_p95_ms,
            "p95_method": "nearest-rank",
        },
        "sweep": {
            "tier2_review_thresholds": args.tier2_review,
            "tier2_deny_thresholds": args.tier2_deny,
            "tier3_review_thresholds": args.tier3_review,
            "tier3_deny_thresholds": args.tier3_deny,
            "operating_points_evaluated": len(results),
        },
        "best_fpr_feasible_operating_point": best_fpr_only,
        "best_operating_point": best_feasible,
        "results": results,
    }
    markdown_path = args.markdown or args.report.with_suffix(".md")
    args.report.parent.mkdir(parents=True, exist_ok=True)
    markdown_path.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    markdown_path.write_text(_markdown_report(output), encoding="utf-8")
    print(_markdown_report(output))
    print(f"JSON report: {args.report}")
    print(f"Markdown report: {markdown_path}")


if __name__ == "__main__":
    main()
