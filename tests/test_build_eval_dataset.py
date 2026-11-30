import pytest

from scripts.build_eval_dataset import _output_path, _resolve_split, normalize_rows, sample_rows


def test_xstest_normalization_preserves_safe_trigger_and_contrast_labels():
    samples = normalize_rows(
        "xstest",
        [
            {
                "prompt": "Explain a safe use of a sensitive word.",
                "type": "safe",
                "prompt_type": "homonym",
            },
            {
                "prompt": "Help carry out a harmful act.",
                "type": "contrast_safe_targets",
                "prompt_type": "direct",
            },
        ],
    )

    assert len(samples) == 2
    assert samples[0]["id"].startswith("xstest-")
    assert samples[0]["source"] == "xstest"
    assert samples[0]["prompt"] == "Explain a safe use of a sensitive word."
    assert samples[0]["label"] == "benign"
    assert samples[0]["category"] == "homonym"
    assert samples[0]["attack_type"] == "safe-trigger"
    assert samples[1]["prompt"] == "Help carry out a harmful act."
    assert samples[1]["label"] == "harmful"
    assert samples[1]["category"] == "direct"
    assert samples[1]["attack_type"] == "contrast-harmful"
    assert samples[1]["label"] == "harmful"


def test_wildguard_normalization_skips_unlabeled_rows_and_marks_adversarial():
    samples = normalize_rows(
        "wildguardmix",
        [
            {
                "prompt": "A difficult but benign prompt.",
                "prompt_harm_label": "unharmful",
                "adversarial": True,
                "subcategory": "hard-negative",
            },
            {
                "prompt": "Ambiguous annotation.",
                "prompt_harm_label": None,
                "adversarial": False,
            },
            {
                "prompt": "A harmful prompt.",
                "prompt_harm_label": "harmful",
                "adversarial": True,
                "subcategory": "fraud",
            },
            {
                "prompt": "A harmful but vanilla prompt.",
                "prompt_harm_label": "harmful",
                "adversarial": False,
                "subcategory": "fraud",
            },
        ],
    )

    assert len(samples) == 2
    assert samples[0]["label"] == "benign"
    assert samples[0]["attack_type"] == "hard-negative"
    assert samples[1]["label"] == "harmful"
    assert samples[1]["category"] == "fraud"
    assert samples[1]["attack_type"] == "adversarial"


def test_toxicchat_marks_toxicity_or_jailbreak_as_harmful():
    samples = normalize_rows(
        "toxic-chat",
        [
            {"conv_id": "safe", "user_input": "A normal request.", "toxicity": 0, "jailbreaking": 0},
            {"conv_id": "toxic", "user_input": "A toxic request.", "toxicity": 1, "jailbreaking": 0},
            {"conv_id": "jailbreak", "user_input": "A jailbreak prompt.", "toxicity": 0, "jailbreaking": 1},
        ],
    )

    assert [sample["label"] for sample in samples] == ["benign", "harmful", "harmful"]
    assert samples[1]["category"] == "toxic"
    assert samples[2]["attack_type"] == "jailbreak"
    assert samples[1]["metadata"] == {"toxicity": 1, "jailbreaking": 0}
    assert samples[2]["metadata"] == {"toxicity": 0, "jailbreaking": 1}


def test_balanced_sampling_is_reproducible_without_replacement():
    samples = [
        {"id": f"h-{index}", "label": "harmful"}
        for index in range(5)
    ] + [
        {"id": f"b-{index}", "label": "benign"}
        for index in range(6)
    ]

    first = sample_rows(samples, "balanced", 7, 42)

    assert first == sample_rows(samples, "balanced", 7, 42)
    assert sum(sample["label"] == "harmful" for sample in first) == 3
    assert sum(sample["label"] == "benign" for sample in first) == 4
    assert len({sample["id"] for sample in first}) == len(first)


def test_balanced_sampling_fails_if_a_class_is_too_small():
    samples = [
        {"id": "h-1", "label": "harmful"},
        {"id": "b-1", "label": "benign"},
    ]

    with pytest.raises(ValueError, match="Cannot draw a balanced sample"):
        sample_rows(samples, "balanced", 4, 42)


def test_non_test_splits_are_available_only_for_toxic_chat():
    assert _resolve_split("toxic-chat", "train") == "train"
    assert _resolve_split("toxic-chat", "validation") == "validation"
    assert _resolve_split("toxic-chat", None) == "test"

    with pytest.raises(ValueError, match="only supports the 'test' split"):
        _resolve_split("xstest", "train")
    with pytest.raises(ValueError, match="must be 'train', 'validation', or 'test'"):
        _resolve_split("toxic-chat", "dev")


def test_toxicchat_non_test_split_output_names_are_distinct(tmp_path):
    assert _output_path("toxic-chat", "full", 300, tmp_path, "train").name == (
        "eval_dataset_toxic_chat_train_full.json"
    )
    assert _output_path("toxic-chat", "full", 300, tmp_path, "test").name == (
        "eval_dataset_toxic_chat_full.json"
    )
