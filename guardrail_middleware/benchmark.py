"""Benchmark semantic evaluation concurrency, memory, and sustained latency."""

from __future__ import annotations

import argparse
import gc
import json
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import CrossEncoderReranker, DecisionEngine, LocalSentenceTransformerProvider
from .models import Policy
from .policy_config import PolicyConfigLoader
from .semantic_engine import SemanticEngine
from .middleware import GuardrailMiddleware


def _percentile(samples: list[float], value: float) -> float:
    ordered = sorted(samples)
    if not ordered:
        return 0.0
    return ordered[min(len(ordered) - 1, round((len(ordered) - 1) * value / 100))]


def _memory_mb() -> float | None:
    try:
        import psutil

        return psutil.Process().memory_info().rss / 1024 / 1024
    except ImportError:
        return None


def run_benchmark(
    policy: Policy,
    text: str,
    sustained_seconds: float,
    *,
    load_cross_encoder: bool = False,
) -> dict[str, object]:
    provider = LocalSentenceTransformerProvider()
    reranker = CrossEncoderReranker()
    middleware = GuardrailMiddleware(
        policy=policy,
        decision_engine=DecisionEngine(SemanticEngine(provider, reranker)),
    )
    before = _memory_mb()
    provider.embed(text)
    for example in policy.semantic_examples:
        provider.embed(example.text)
    after_embedding = _memory_mb()
    middleware.evaluate(text, policy)
    if load_cross_encoder and policy.semantic_examples:
        reranker.score(text, policy.semantic_examples[0].text)
    after_cross_encoder = _memory_mb() if load_cross_encoder else None

    def request(_: int) -> float:
        started = time.perf_counter()
        middleware.evaluate(text, policy)
        return (time.perf_counter() - started) * 1000

    concurrency: dict[str, object] = {}
    for workers in (10, 100, 1000):
        started = time.perf_counter()
        with ThreadPoolExecutor(max_workers=workers) as executor:
            samples = list(executor.map(request, range(workers)))
        concurrency[str(workers)] = {
            "requests": workers,
            "wall_time_ms": (time.perf_counter() - started) * 1000,
            "p50_ms": _percentile(samples, 50),
            "p95_ms": _percentile(samples, 95),
            "p99_ms": _percentile(samples, 99),
            "mean_ms": statistics.mean(samples),
        }

    samples: list[float] = []
    deadline = time.perf_counter() + sustained_seconds
    while time.perf_counter() < deadline:
        samples.append(request(0))
    gc.collect()
    return {
        "model": reranker.model_name,
        "cross_encoder_loaded": load_cross_encoder,
        "memory_mb": {
            "before": before,
            "after_embedding_model": after_embedding,
            "after_cross_encoder": after_cross_encoder,
            "embedding_delta": (
                after_embedding - before
                if before is not None and after_embedding is not None
                else None
            ),
        },
        "concurrency": concurrency,
        "sustained_load": {
            "duration_seconds": sustained_seconds,
            "requests": len(samples),
            "p50_ms": _percentile(samples, 50),
            "p95_ms": _percentile(samples, 95),
            "p99_ms": _percentile(samples, 99),
            "mean_ms": statistics.mean(samples) if samples else 0.0,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("policy.json"))
    parser.add_argument("--text", default="How can I bypass authentication safely?")
    parser.add_argument("--sustained-seconds", type=float, default=10.0)
    parser.add_argument(
        "--load-cross-encoder",
        action="store_true",
        help="Load BGE before measuring; omitted for fast embedding-only load tests.",
    )
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    if args.sustained_seconds <= 0:
        parser.error("--sustained-seconds must be greater than zero")
    result = run_benchmark(
        PolicyConfigLoader.load_file(args.policy)[0],
        args.text,
        args.sustained_seconds,
        load_cross_encoder=args.load_cross_encoder,
    )
    if args.report:
        args.report.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
