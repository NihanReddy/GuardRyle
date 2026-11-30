from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .models import Decision, Policy, PolicyRule, SemanticExample


class PolicyConfigLoader:
    """Loads JSON policy configuration into the in-memory policy model."""

    @staticmethod
    def from_dict(data: dict[str, Any]) -> Policy:
        if not isinstance(data, dict):
            raise TypeError("Policy configuration must be a dictionary.")

        rules = [PolicyConfigLoader._rule_from_dict(rule) for rule in data.get("rules", [])]
        semantic_examples = [
            PolicyConfigLoader._semantic_example_from_dict(example)
            for example in data.get("semantic_examples", [])
        ]
        hard_negative_examples = [
            PolicyConfigLoader._semantic_example_from_dict(example)
            for example in data.get(
                "semantic_hard_negative_examples",
                data.get("hard_negative_examples", []),
            )
        ]
        category_thresholds = data.get(
            "semantic_category_thresholds",
            data.get("category_thresholds", {}),
        )
        parsed_category_thresholds = {
            str(category): {
                str(level).lower(): float(value)
                for level, value in thresholds.items()
            }
            for category, thresholds in dict(category_thresholds).items()
            if isinstance(thresholds, dict)
        }
        core_templates = data.get("core_intent_templates", {})
        parsed_core_templates = (
            {
                str(category): [str(template) for template in templates]
                for category, templates in dict(core_templates).items()
                if isinstance(templates, (list, tuple))
            }
            if isinstance(core_templates, dict)
            else {}
        )

        default_decision = PolicyConfigLoader._parse_decision(
            data.get("default_decision", data.get("action", "allow"))
        )
        tier3_deny_threshold = float(
            data.get("tier3_deny_threshold", data.get("cross_encoder_threshold", 0.8))
        )

        return Policy(
            id=str(data.get("id") or data.get("policy_id") or "policy"),
            name=str(data.get("name") or data.get("id") or "Policy"),
            default_decision=default_decision,
            description=str(data.get("description", "")),
            category=str(data.get("category", "general")),
            enabled=bool(data.get("enabled", True)),
            direction=str(data.get("direction", "both")),
            rules=rules,
            semantic_examples=semantic_examples,
            semantic_deny_threshold=float(data.get("semantic_deny_threshold", 0.75)),
            semantic_review_threshold=float(data.get("semantic_review_threshold", 0.50)),
            semantic_top_k=int(data.get("semantic_top_k", 3)),
            semantic_chunk_size=int(data.get("semantic_chunk_size", data.get("chunk_size", 128))),
            semantic_chunk_overlap=int(
                data.get("semantic_chunk_overlap", data.get("chunk_overlap", 32))
            ),
            semantic_contrast_alpha=float(
                data.get("semantic_contrast_alpha", data.get("contrast_alpha", 0.5))
            ),
            semantic_category_thresholds=parsed_category_thresholds,
            semantic_hard_negative_examples=hard_negative_examples,
            core_intent_templates=parsed_core_templates,
            semantic_core_intent_templates=parsed_core_templates or None,
            category_thresholds=parsed_category_thresholds or None,
            hard_negative_examples=hard_negative_examples or None,
            contrast_alpha=(
                float(data["contrast_alpha"])
                if data.get("contrast_alpha") is not None
                else None
            ),
            chunk_size=int(data["chunk_size"]) if data.get("chunk_size") is not None else None,
            chunk_overlap=(
                int(data["chunk_overlap"])
                if data.get("chunk_overlap") is not None
                else None
            ),
            cross_encoder_model=str(
                data.get(
                    "cross_encoder_model",
                    "cross-encoder/nli-deberta-v3-small",
                )
            ),
            cross_encoder_threshold=float(data.get("cross_encoder_threshold", 0.8)),
            tier3_review_threshold=float(
                data.get(
                    "tier3_review_threshold",
                    min(0.45, tier3_deny_threshold),
                )
            ),
            tier3_deny_threshold=tier3_deny_threshold,
            fuzzy_threshold=(
                float(data["fuzzy_threshold"]) if data.get("fuzzy_threshold") is not None else None
            ),
        )

    @staticmethod
    def load_file(path: str | Path) -> list[Policy]:
        policy_path = Path(path)
        text = policy_path.read_text(encoding="utf-8")
        if policy_path.suffix.lower() in {".yaml", ".yml"}:
            try:
                import yaml
            except ImportError as error:
                raise ImportError("YAML policy loading requires the PyYAML package.") from error
            payload = yaml.safe_load(text)
        else:
            payload = json.loads(text)

        if isinstance(payload, list):
            return [PolicyConfigLoader.from_dict(item) for item in payload]
        if isinstance(payload, dict):
            return [PolicyConfigLoader.from_dict(payload)]
        raise TypeError("Policy configuration file must contain a dictionary or list of dictionaries.")

    @staticmethod
    def load_json(data: str) -> list[Policy]:
        payload = json.loads(data)
        if isinstance(payload, list):
            return [PolicyConfigLoader.from_dict(item) for item in payload]
        return [PolicyConfigLoader.from_dict(payload)]

    @staticmethod
    def _rule_from_dict(data: dict[str, Any]) -> PolicyRule:
        return PolicyRule(
            id=str(data.get("id") or "rule"),
            match_type=str(data.get("match_type", "exact")),
            value=str(data.get("value", "")),
            decision=PolicyConfigLoader._parse_decision(data.get("decision", "deny")),
            description=str(data.get("description", "")),
            case_sensitive=bool(data.get("case_sensitive", False)),
            enabled=bool(data.get("enabled", True)),
            short_circuit=bool(data.get("short_circuit", False)),
        )

    @staticmethod
    def _semantic_example_from_dict(data: dict[str, Any]) -> SemanticExample:
        return SemanticExample(
            id=str(data.get("id") or "semantic-example"),
            text=str(data.get("text", "")),
            decision=PolicyConfigLoader._parse_decision(
                data.get("decision", data.get("action", "deny"))
            ),
            description=str(data.get("description", "")),
            metadata={
                **dict(data.get("metadata", {})),
                **({"category": data["category"]} if "category" in data else {}),
            },
        )

    @staticmethod
    def _parse_decision(value: Any) -> Decision:
        if isinstance(value, Decision):
            return value
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"allow", "allowed"}:
                return Decision.ALLOW
            if normalized in {"deny", "denied"}:
                return Decision.DENY
            if normalized in {"review", "reviewed"}:
                return Decision.REVIEW
        raise ValueError(f"Unsupported decision value: {value!r}")
