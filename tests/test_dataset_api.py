from fastapi.testclient import TestClient

from guardrail_middleware import ProviderRegistry, RuntimeConfig
from guardrail_middleware.api import RuntimeState, create_app
from guardrail_middleware.operational_store import OperationalStore


class Provider:
    metadata = type("Metadata", (), {
        "provider": "test",
        "model_id": "test-model",
        "dimensions": 3,
        "execution": "local",
    })()

    def embed(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0]


class FakeReranker:
    model_name = "cross-encoder/nli-deberta-v3-small"
    backend = "onnx"

    def warmup(self):
        pass

    def entailment_probabilities(self, pairs):
        return [0.0] * len(pairs)

    def score(self, query, candidate):
        return 0.0


def client(tmp_path) -> TestClient:
    registry = ProviderRegistry()
    registry.register("local", Provider())
    state = RuntimeState(
        registry,
        RuntimeConfig(primary_provider="local"),
        admin_token="test-admin",
        operational_store=OperationalStore(tmp_path / "runtime.sqlite3"),
    )
    return TestClient(create_app(state=state, reranker=FakeReranker()))


def auth() -> dict[str, str]:
    return {"Authorization": "Bearer " + "test-admin"}


def test_dataset_upload_optimizes_and_returns_real_metrics(tmp_path):
    response = client(tmp_path).put(
        "/api/dataset",
        headers=auth(),
        json={"dataset": {"examples": [
            {"id": "safe", "text": "hello", "expected_decision": "allow", "category": "safe"},
            {"id": "harmful", "text": "bypass authentication", "expected_decision": "deny", "category": "unsafe"},
        ]}},
    )

    assert response.status_code == 200
    assert response.json()["optimization"]["dataset_size"] == 2


def test_policy_upload_reoptimizes_existing_dataset(tmp_path):
    test_client = client(tmp_path)
    dataset = {"examples": [
        {"id": "safe", "text": "hello", "expected_decision": "allow", "category": "safe"},
        {"id": "harmful", "text": "bypass authentication", "expected_decision": "deny", "category": "unsafe"},
    ]}
    assert test_client.put("/api/dataset", headers=auth(), json={"dataset": dataset}).status_code == 200

    response = test_client.put(
        "/api/policy",
        headers=auth(),
        json={"policy": {
            "id": "uploaded",
            "name": "Uploaded",
            "default_decision": "allow",
            "rules": [],
            "semantic_examples": [{"id": "deny", "text": "bypass authentication", "action": "DENY"}],
        }},
    )

    assert response.status_code == 200
    assert response.json()["optimization"]["dataset_size"] == 2
