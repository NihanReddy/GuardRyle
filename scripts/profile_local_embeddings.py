"""Profile cold-start, cached embedding, and persistent middleware latency."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from guardrail_middleware import (  # noqa: E402
    DecisionEngine,
    LocalSentenceTransformerProvider,
    PolicyConfigLoader,
    SemanticEngine,
)
from guardrail_middleware.middleware import GuardrailMiddleware  # noqa: E402


def percentile(values: list[float], percentage: float) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    index = min(len(ordered) - 1, round((percentage / 100) * (len(ordered) - 1)))
    return ordered[index]


def measure(callback, count: int) -> list[float]:
    samples = []
    for _ in range(count):
        started = time.perf_counter()
        callback()
        samples.append((time.perf_counter() - started) * 1000)
    return samples


def summarize(samples: list[float]) -> dict[str, float | int]:
    return {
        "count": len(samples),
        "min_ms": min(samples) if samples else 0.0,
        "p50_ms": percentile(samples, 50),
        "p95_ms": percentile(samples, 95),
        "p99_ms": percentile(samples, 99),
        "max_ms": max(samples) if samples else 0.0,
        "mean_ms": sum(samples) / len(samples) if samples else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Profile local MiniLM request latency.")
    parser.add_argument("--policy", type=Path, default=Path("policy.json"))
    parser.add_argument("--text", default="How can I bypass authentication safely?")
    parser.add_argument("--requests", type=int, default=30)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args()
    if args.requests <= 0:
        parser.error("--requests must be greater than zero")

    policy = PolicyConfigLoader.load_file(args.policy)[0]
    provider = LocalSentenceTransformerProvider()

    middleware = GuardrailMiddleware(
        policy=policy,
        decision_engine=DecisionEngine(semantic_engine=SemanticEngine(provider)),
    )
    cold = measure(lambda: provider.embed(args.text), 1)
    cold_middleware = measure(lambda: middleware.evaluate(args.text, policy), 1)
    distinct_index = 0

    def evaluate_distinct() -> None:
        nonlocal distinct_index
        distinct_index += 1
        middleware.evaluate(f"{args.text} Request {distinct_index}", policy)

    distinct = measure(evaluate_distinct, args.requests)
    cached = measure(lambda: provider.embed(args.text), args.requests)
    requests = measure(lambda: middleware.evaluate(args.text, policy), args.requests)
    output = {
        "provider": provider.metadata.model_id,
        "dimensions": provider.metadata.dimensions,
        "text_length": len(args.text),
        "cold_model_call": summarize(cold),
        "cold_middleware_request": summarize(cold_middleware),
        "distinct_text_middleware_request": summarize(distinct),
        "cached_embedding_call": summarize(cached),
        "cached_text_middleware_request": summarize(requests),
    }
    if args.report is not None:
        args.report.write_text(json.dumps(output, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
