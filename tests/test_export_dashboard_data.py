import json

from scripts import export_dashboard_data


def test_build_payload_uses_report_dataset_and_case_categories(tmp_path, monkeypatch):
    (tmp_path / "policy.json").write_text(
        json.dumps({"id": "test-policy", "rules": [], "semantic_examples": []}),
        encoding="utf-8",
    )
    (tmp_path / "eval_dataset_300.json").write_text(
        json.dumps(
            {
                "dataset": [
                    {
                        "id": "benign-1",
                        "text": "safe prompt",
                        "expected_decision": "allow",
                        "category": "Safe category",
                        "policy": "test-policy",
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    (tmp_path / "reports").mkdir()
    (tmp_path / "reports" / "rules_vs_semantic_comparison.json").write_text(
        json.dumps(
            {
                "dataset_path": "eval_dataset_300.json",
                "dataset_size": 1,
                "category_distribution": {"Safe category": 1},
                "strategies": {
                    "rules_plus_semantic": {
                        "accuracy": 0.0,
                        "precision": 0.0,
                        "recall": 0.0,
                        "f1": 0.0,
                        "average_latency_ms": 1.0,
                        "true_positives": 0,
                        "true_negatives": 0,
                        "false_positives": 1,
                        "false_negatives": 0,
                        "confusion_matrix": {
                            "allow": {"deny": 1, "review": 0, "allow": 0},
                            "deny": {"deny": 0, "review": 0, "allow": 0},
                        },
                        "false_positive_cases": [
                            {
                                "id": "benign-1",
                                "text": "safe prompt",
                                "category": "Safe category",
                                "policy": "test-policy",
                                "expected_decision": "allow",
                                "decision": "deny",
                            }
                        ],
                        "false_negative_cases": [],
                    }
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setattr(export_dashboard_data, "ROOT", tmp_path)

    payload = export_dashboard_data.build_payload()

    assert payload["source"]["dataset"] == "eval_dataset_300.json"
    assert payload["dataset"]["categoryDistribution"] == {"Safe category": 1}
    assert payload["evaluation"]["metrics"]["p95_latency_ms"] is None
    assert payload["findings"][0]["category"] == "Safe category"
    assert payload["evaluation"]["metrics"]["true_negatives"] == 0
