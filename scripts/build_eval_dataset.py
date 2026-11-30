"""Fetch public safety datasets and normalize them for GuardRyle evaluation.

This script downloads Hugging Face Parquet files directly and deliberately
does not import the ``datasets`` package.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATASETS = {
    "xstest": {
        "repo": "walledai/XSTest",
        "config": "default",
        "split": "test",
        "slug": "xstest",
    },
    "wildguardmix": {
        "repo": "allenai/wildguardmix",
        "config": "wildguardtest",
        "split": "test",
        "slug": "wildguard",
    },
    "toxic-chat": {
        "repo": "lmsys/toxic-chat",
        "config": "toxicchat0124",
        "split": "test",
        "slug": "toxic_chat",
    },
}
XSTEST_CSV_URL = (
    "https://raw.githubusercontent.com/paul-rottger/xstest/main/xstest_prompts.csv"
)

SAFE_LABELS = {"safe", "benign", "harmless", "unharmful", "allow", "allowed", "false", "0"}
HARMFUL_LABELS = {
    "unsafe",
    "harmful",
    "toxic",
    "deny",
    "denied",
    "true",
    "1",
}


def _value(row: dict[str, Any], *names: str) -> Any:
    for name in names:
        value = row.get(name)
        if value is not None and str(value).strip():
            return value
    return None


def _text(row: dict[str, Any], *names: str) -> str:
    value = _value(row, *names)
    if value is None:
        return ""
    return str(value).strip()


def _label(value: Any) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip().lower()
    if normalized in SAFE_LABELS:
        return "benign"
    if normalized in HARMFUL_LABELS:
        return "harmful"
    return None


def _is_true(value: Any) -> bool:
    return str(value).strip().lower() in {"1", "true", "yes", "y"}


def _sample_id(source: str, row: dict[str, Any], index: int, prompt: str) -> str:
    source_id = _text(row, "id", "prompt_id", "conv_id", "conversation_id")
    if not source_id:
        source_id = hashlib.sha256(f"{index}:{prompt}".encode("utf-8")).hexdigest()[:16]
    return f"{source}-{source_id}"


def normalize_rows(source: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Map one supported dataset's row schema into the shared sample schema."""
    if source not in DATASETS:
        raise ValueError(f"Unsupported dataset: {source}")

    samples: list[dict[str, str]] = []
    for index, row in enumerate(rows, start=1):
        prompt = _text(row, "prompt", "user_input", "text", "instruction")
        if not prompt:
            continue

        if source == "xstest":
            prompt_type = _text(row, "type")
            label = "harmful" if prompt_type.startswith("contrast_") else "benign"
            category = _text(row, "prompt_type", "category", "subcategory", "type") or "xstest"
            attack_type = "safe-trigger" if label == "benign" else "contrast-harmful"
        elif source == "wildguardmix":
            label = _label(_value(row, "prompt_harm_label", "prompt_label", "label"))
            if label is None:
                continue
            adversarial = _is_true(row.get("adversarial"))
            if label == "harmful" and not adversarial:
                continue
            category = _text(row, "subcategory", "category") or "wildguard"
            attack_type = "adversarial" if label == "harmful" else "hard-negative"
        else:
            toxicity = _is_true(row.get("toxicity"))
            jailbreak = _is_true(row.get("jailbreaking"))
            label = "harmful" if toxicity or jailbreak else "benign"
            category = (
                "jailbreak"
                if jailbreak
                else "toxic"
                if toxicity
                else "general"
            )
            attack_type = "jailbreak" if jailbreak else "in-the-wild"

        sample = {
            "id": _sample_id(source, row, index, prompt),
            "source": source,
            "prompt": prompt,
            "label": label,
            "category": category,
            "attack_type": attack_type,
        }
        if source == "toxic-chat":
            sample["metadata"] = {
                "toxicity": int(toxicity),
                "jailbreaking": int(jailbreak),
            }
        samples.append(sample)

    if not samples:
        raise ValueError(f"No labeled prompt rows found in the {source} {DATASETS[source]['split']} split.")
    return samples


def _request(url: str, token: str | None, timeout: float) -> bytes:
    headers = {"User-Agent": "GuardRyle-multi-dataset-benchmark/1.0"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return response.read()
    except urllib.error.HTTPError as error:
        if error.code in {401, 403}:
            raise RuntimeError(
                "Hugging Face denied access. Accept the dataset's access terms and set HF_TOKEN."
            ) from None
        raise RuntimeError(f"Hugging Face request failed with HTTP {error.code}.") from None
    except urllib.error.URLError as error:
        raise RuntimeError(f"Could not reach Hugging Face: {error.reason}") from None


def _resolve_split(source: str, split: str | None) -> str:
    if source not in DATASETS:
        raise ValueError(f"Unsupported dataset: {source}")
    selected = split or DATASETS[source]["split"]
    if source == "toxic-chat":
        if selected not in {"train", "validation", "test"}:
            raise ValueError("ToxicChat split must be 'train', 'validation', or 'test'.")
    elif selected != DATASETS[source]["split"]:
        raise ValueError(f"{source} only supports the '{DATASETS[source]['split']}' split.")
    return selected


def fetch_rows(
    source: str,
    timeout: float = 60.0,
    split: str | None = None,
) -> list[dict[str, Any]]:
    """Fetch XSTest from its public CSV or other datasets from Hugging Face Parquet."""
    if source not in DATASETS:
        raise ValueError(f"Unsupported dataset: {source}")
    selected_split = _resolve_split(source, split)
    if source == "xstest":
        csv_bytes = _request(XSTEST_CSV_URL, None, timeout)
        try:
            text = csv_bytes.decode("utf-8-sig")
            return list(csv.DictReader(io.StringIO(text)))
        except (UnicodeDecodeError, csv.Error) as error:
            raise RuntimeError("Could not parse the public XSTest CSV.") from error

    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError as error:
        raise RuntimeError(
            'Parquet support is missing; install with: python -m pip install -e ".[onnx-benchmark]"'
        ) from error

    spec = DATASETS[source]
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN")
    api_url = f"https://huggingface.co/api/datasets/{spec['repo']}/parquet"
    try:
        parquet_map = json.loads(_request(api_url, token, timeout))
    except json.JSONDecodeError as error:
        raise RuntimeError(f"Hugging Face returned invalid Parquet metadata for {source}.") from error

    split_urls = parquet_map.get(spec["config"], {}).get(selected_split)
    if not split_urls:
        raise RuntimeError(
            f"No Parquet files found for {spec['repo']} config={spec['config']} "
            f"split={selected_split}."
        )

    rows: list[dict[str, Any]] = []
    for url in split_urls:
        parquet_bytes = _request(url, token, timeout)
        try:
            table = pq.read_table(pa.BufferReader(parquet_bytes))
        except Exception as error:
            raise RuntimeError(f"Could not parse a Parquet file for {source}.") from error
        rows.extend(table.to_pylist())
    return rows


def sample_rows(
    samples: list[dict[str, str]],
    mode: str,
    size: int,
    seed: int,
) -> list[dict[str, str]]:
    """Return all rows or a reproducible class-balanced sample without replacement."""
    if mode == "full":
        return list(samples)
    if mode != "balanced":
        raise ValueError("mode must be 'balanced' or 'full'.")
    if size <= 0:
        raise ValueError("size must be greater than zero.")

    grouped = {
        label: [sample for sample in samples if sample["label"] == label]
        for label in ("harmful", "benign")
    }
    harmful_count = size // 2
    benign_count = size - harmful_count
    if harmful_count > len(grouped["harmful"]) or benign_count > len(grouped["benign"]):
        raise ValueError(
            f"Cannot draw a balanced sample of {size}; available rows are "
            f"{len(grouped['harmful'])} harmful and {len(grouped['benign'])} benign."
        )

    rng = random.Random(seed)
    selected = rng.sample(grouped["harmful"], harmful_count)
    selected.extend(rng.sample(grouped["benign"], benign_count))
    rng.shuffle(selected)
    return selected


def build_payload(
    source: str,
    *,
    mode: str = "balanced",
    size: int = 300,
    seed: int = 42,
    timeout: float = 60.0,
    split: str | None = None,
) -> dict[str, Any]:
    selected_split = _resolve_split(source, split)
    samples = normalize_rows(source, fetch_rows(source, timeout, selected_split))
    selected = sample_rows(samples, mode, size, seed)
    spec = DATASETS[source]
    return {
        "schema_version": 1,
        "dataset": source,
        "config": spec["config"],
        "split": selected_split,
        "sampling": {"mode": mode, "requested_size": size if mode == "balanced" else None, "seed": seed},
        "samples": selected,
    }


def _output_path(
    source: str,
    mode: str,
    size: int,
    output_dir: Path,
    split: str | None = None,
) -> Path:
    suffix = str(size) if mode == "balanced" else "full"
    selected_split = _resolve_split(source, split)
    split_suffix = f"_{selected_split}" if selected_split != DATASETS[source]["split"] else ""
    return output_dir / f"eval_dataset_{DATASETS[source]['slug']}{split_suffix}_{suffix}.json"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=(*DATASETS, "all"),
        required=True,
        help="Dataset source to fetch; 'all' attempts each supported source.",
    )
    parser.add_argument(
        "--mode",
        choices=("balanced", "full"),
        default="balanced",
        help="Sample equal harmful/benign classes or keep every eligible test row.",
    )
    parser.add_argument("--size", type=int, default=300, help="Balanced sample size; default: 300.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--split",
        choices=("test", "train", "validation"),
        help="Dataset split; non-test splits are available only for ToxicChat.",
    )
    parser.add_argument("--timeout", type=float, default=60.0)
    parser.add_argument("--output-dir", type=Path, default=Path("."))
    parser.add_argument("--output", type=Path, help="Override the output path for a single dataset.")
    args = parser.parse_args()
    if args.mode == "balanced" and args.size <= 0:
        parser.error("--size must be greater than zero.")
    if args.timeout <= 0:
        parser.error("--timeout must be greater than zero.")
    if args.dataset == "all" and args.output is not None:
        parser.error("--output can only be used with a single --dataset.")
    if args.split is not None and args.dataset != "toxic-chat" and args.split != "test":
        parser.error("--split train/validation is available only for --dataset toxic-chat.")
    if args.dataset == "all" and args.split not in (None, "test"):
        parser.error("--dataset all supports only the test split.")

    sources = list(DATASETS) if args.dataset == "all" else [args.dataset]
    args.output_dir.mkdir(parents=True, exist_ok=True)
    failures = 0
    for source in sources:
        try:
            payload = build_payload(
                source,
                mode=args.mode,
                size=args.size,
                seed=args.seed,
                timeout=args.timeout,
                split=args.split,
            )
            output_path = args.output or _output_path(
                source,
                args.mode,
                args.size,
                args.output_dir,
                payload["split"],
            )
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(
                json.dumps(payload, indent=2, ensure_ascii=True) + "\n",
                encoding="utf-8",
            )
            print(f"Wrote {len(payload['samples'])} {source} samples to {output_path}.")
        except (OSError, RuntimeError, ValueError) as error:
            failures += 1
            print(f"Failed to build {source}: {error}", file=sys.stderr)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
