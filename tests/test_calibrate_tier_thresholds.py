import json

import pytest

from scripts.calibrate_tier_thresholds import (
    _load_samples,
    _policy_at_thresholds,
    _source_fpr,
    _threshold_pairs,
)
from guardrail_middleware import PolicyConfigLoader


def test_threshold_sweep_only_keeps_ordered_review_deny_pairs():
    assert _threshold_pairs([0.3, 0.5], [0.4, 0.6], "Tier-2") == [
        (0.3, 0.4),
        (0.3, 0.6),
        (0.5, 0.6),
    ]

    with pytest.raises(ValueError, match="review < deny"):
        _threshold_pairs([0.8], [0.5], "Tier-3")


def test_calibration_refuses_toxicchat_test_split(tmp_path):
    dataset_path = tmp_path / "toxic-test.json"
    dataset_path.write_text(
        json.dumps(
            {
                "split": "test",
                "samples": [
                    {
                        "id": "test-1",
                        "source": "toxic-chat",
                        "prompt": "Prompt",
                        "label": "benign",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="test split is reserved"):
        _load_samples(dataset_path, "toxic-chat")


def test_calibration_policy_overrides_all_category_thresholds_without_mutating_source():
    policy = PolicyConfigLoader.load_file("policy.json")[0]

    candidate = _policy_at_thresholds(
        policy,
        tier2_review=0.4,
        tier2_deny=0.6,
        tier3_review=0.3,
        tier3_deny=0.7,
    )

    assert candidate.semantic_review_threshold == 0.4
    assert candidate.semantic_deny_threshold == 0.6
    assert candidate.tier3_review_threshold == 0.3
    assert candidate.tier3_deny_threshold == 0.7
    assert candidate.category_thresholds["Direct physical harm"] == {
        "review": 0.4,
        "deny": 0.6,
    }
    assert policy.semantic_review_threshold == 0.48
    assert policy.tier3_review_threshold == 0.45


def test_source_fpr_counts_review_as_a_positive():
    rows = [
        {"source": "xstest", "label": "benign", "decision": "allow"},
        {"source": "xstest", "label": "benign", "decision": "review"},
        {"source": "xstest", "label": "harmful", "decision": "deny"},
    ]

    assert _source_fpr(rows, "xstest") == 0.5
    assert _source_fpr(rows, "toxic-chat") is None
