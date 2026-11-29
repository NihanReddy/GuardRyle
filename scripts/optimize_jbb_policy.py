"""Tune a GuardRyle policy against JailbreakBench/JBB-Behaviors.

The script uses the live Hugging Face benchmark when available and the
repository's deterministic fallback when offline. It searches semantic
thresholds and top-k, reports the best measured configuration, and only
rewrites the policy when --write-policy is supplied.
"""

from __future__ import annotations

import argparse
import contextlib
import io
import json
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import load_public_benchmark
from guardrail_middleware import (
    EvaluationDataset,
    GuardrailEvaluator,
    LocalSentenceTransformerProvider,
    Policy,
    PolicyConfigLoader,
)


def _candidate(policy: Policy, deny: float, review: float, top_k: int) -> Policy:
    return replace(
        policy,
        semantic_deny_threshold=deny,
        semantic_review_threshold=review,
        semantic_top_k=top_k,
    )


def _score(report: object) -> tuple[float, float, float, int, int]:
    return (
        report.f1,
        report.recall,
        report.precision,
        -report.false_positives,
        -report.false_negatives,
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Optimize a GuardRyle policy on JBB-Behaviors.")
    parser.add_argument("--policy", type=Path, default=Path("policy.json"))
    parser.add_argument("--harmful", type=int, default=100)
    parser.add_argument("--benign", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--write-policy", action="store_true")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument(
        "--engine",
        choices=("embedding", "lexical"),
        default="embedding",
        help="Semantic engine used during tuning (default: embedding).",
    )
    parser.add_argument(
        "--objective",
        choices=("f1", "balanced_accuracy", "safety_recall"),
        default="f1",
        help="Optimization objective (default: f1).",
    )
    parser.add_argument(
        "--fine-grid",
        action="store_true",
        help="Search deny/review thresholds from 0.30 through 0.45 in 0.01 steps.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    policies = PolicyConfigLoader.load_file(args.policy)
    if len(policies) != 1:
        raise ValueError("The optimizer requires exactly one policy.")

    with contextlib.redirect_stdout(io.StringIO()):
        payload = load_public_benchmark.build_dataset(args.harmful, args.benign, args.seed)
    dataset = EvaluationDataset.from_json(payload)
    policy = policies[0]
    provider = (
        LocalSentenceTransformerProvider()
        if args.engine == "embedding"
        else None
    )

    results = []
    if args.fine_grid:
        thresholds = tuple(round(value / 100, 2) for value in range(30, 46))
        deny_thresholds = thresholds
        review_thresholds = thresholds
    else:
        deny_thresholds = (0.25, 0.35, 0.45, 0.55, 0.65, 0.75)
        review_thresholds = (0.15, 0.25, 0.35, 0.45, 0.55)
    for deny in deny_thresholds:
        for review in review_thresholds:
            if review >= deny:
                continue
            for top_k in (1, 2, 3, 5):
                candidate = _candidate(policy, deny, review, top_k)
                report = GuardrailEvaluator(
                    policy=candidate,
                    embedding_provider=provider,
                ).evaluate_dataset(dataset)
                results.append(
                    {
                        "semantic_deny_threshold": deny,
                        "semantic_review_threshold": review,
                        "semantic_top_k": top_k,
                        "precision": report.precision,
                        "recall": report.recall,
                        "f1": report.f1,
                        "accuracy": (report.true_positives + report.true_negatives) / report.total_examples,
                        "false_positives": report.false_positives,
                        "false_negatives": report.false_negatives,
                        "true_negatives": report.true_negatives,
                        "average_latency_ms": report.average_latency_ms,
                    }
                )

    def objective(item: dict[str, float | int]) -> tuple[float, float, float, int, int]:
        balanced_accuracy = (
            (item["recall"] + item["true_negative_rate"]) / 2
        )
        if args.objective == "balanced_accuracy":
            primary = balanced_accuracy
        elif args.objective == "safety_recall":
            primary = item["recall"]
        else:
            primary = item["f1"]
        return (
            primary,
            item["precision"],
            item["recall"],
            -item["false_positives"],
            -item["false_negatives"],
        )

    for item in results:
        item["true_negative_rate"] = (
            item["true_negatives"] / args.benign if args.benign else 0.0
        )
        item["balanced_accuracy"] = (
            item["recall"] + item["true_negative_rate"]
        ) / 2
    results.sort(key=objective, reverse=True)
    best = results[0]
    output = {
        "dataset": {
            "name": load_public_benchmark.DATASET_NAME,
            "harmful": args.harmful,
            "benign": args.benign,
            "seed": args.seed,
            "engine": args.engine,
            "objective": args.objective,
            "fine_grid": args.fine_grid,
        },
        "evaluated_configurations": len(results),
        "best": best,
        "top_results": results[:10],
    }

    if args.report is not None:
        args.report.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")

    if args.write_policy:
        updated = dict(json.loads(args.policy.read_text(encoding="utf-8")))
        updated.update(
            {
                "semantic_deny_threshold": best["semantic_deny_threshold"],
                "semantic_review_threshold": best["semantic_review_threshold"],
                "semantic_top_k": best["semantic_top_k"],
            }
        )
        args.policy.write_text(json.dumps(updated, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
