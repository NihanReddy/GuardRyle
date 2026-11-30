import sys
from types import ModuleType

import pytest

from guardrail_middleware import (
    Decision,
    EmbeddingModel,
    LocalSentenceTransformerProvider,
    Policy,
    SemanticExample,
    StreamBuffer,
    StreamingGuardrailMiddleware,
    VectorStore,
)


def test_embedding_model_generates_vector_for_text():
    model = EmbeddingModel()
    vector = model.embed("bypass authentication")

    assert isinstance(vector, list)
    assert len(vector) > 0


def test_embedding_model_uses_onnx_backend_from_environment(monkeypatch):
    captured = {}

    class FakeSentenceTransformer:
        def __init__(self, model_name, *, backend, model_kwargs):
            captured["model_name"] = model_name
            captured["backend"] = backend
            captured["model_kwargs"] = model_kwargs

        def encode(self, texts, *, batch_size, show_progress_bar, convert_to_numpy, normalize_embeddings):
            class Vector:
                def tolist(self):
                    return [[0.25, 0.5] for _ in texts]

            assert isinstance(texts, list)
            assert batch_size == len(texts)
            assert show_progress_bar is False
            assert convert_to_numpy is True
            assert normalize_embeddings is False
            return Vector()

    module = ModuleType("sentence_transformers")
    module.SentenceTransformer = FakeSentenceTransformer
    monkeypatch.setitem(sys.modules, "sentence_transformers", module)
    monkeypatch.setattr(
        "guardrail_middleware.embedding_model.prepare_onnx_model",
        lambda model_path, **kwargs: (
            model_path,
            {"provider": "CPUExecutionProvider", **kwargs},
        ),
    )
    monkeypatch.setenv("GUARDRYLE_EMBEDDING_BACKEND", "onnx")
    monkeypatch.setenv("GUARDRYLE_EMBEDDING_MODEL_PATH", "/models/minilm")

    model = EmbeddingModel()

    assert model.embed("test") == [0.25, 0.5]
    assert captured == {
        "model_name": "/models/minilm",
        "backend": "onnx",
        "model_kwargs": {
            "provider": "CPUExecutionProvider",
            "quantize": True,
            "intra_op_num_threads": 4,
        },
    }


def test_embedding_model_batches_inputs_in_one_encode_call(monkeypatch):
    calls = []

    class FakeSentenceTransformer:
        def encode(self, texts, **kwargs):
            calls.append((texts, kwargs))
            return [[float(index), 1.0] for index, _ in enumerate(texts)]

    model = EmbeddingModel()
    model._model = FakeSentenceTransformer()

    vectors = model.embed_many(["first", "second", "third"])

    assert vectors == [[0.0, 1.0], [1.0, 1.0], [2.0, 1.0]]
    assert len(calls) == 1
    assert calls[0][0] == ["first", "second", "third"]
    assert calls[0][1]["batch_size"] == 3


def test_local_provider_batches_only_uncached_unique_texts(monkeypatch):
    class StubEmbeddingModel:
        dimension = 2

        def __init__(self, *args, **kwargs):
            self.calls = []

        def embed_many(self, texts):
            self.calls.append(list(texts))
            return [[float(len(text)), 1.0] for text in texts]

    monkeypatch.setattr("guardrail_middleware.providers.EmbeddingModel", StubEmbeddingModel)
    provider = LocalSentenceTransformerProvider()

    vectors = provider.embed_many(["same", "other", "same"])
    repeated = provider.embed_many(["same", "other"])

    assert vectors == [repeated[0], repeated[1], repeated[0]]
    assert provider._model.calls == [["same", "other"]]


def test_embedding_model_rejects_unknown_backend(monkeypatch):
    monkeypatch.setenv("GUARDRYLE_EMBEDDING_BACKEND", "unknown")

    with pytest.raises(ValueError, match="GUARDRYLE_EMBEDDING_BACKEND"):
        EmbeddingModel()


def test_onnx_backend_does_not_silently_fall_back(monkeypatch):
    model = EmbeddingModel(backend="onnx")

    def fail_to_load():
        raise RuntimeError("ONNX backend failed to initialize")

    monkeypatch.setattr(model, "_load_model", fail_to_load)

    with pytest.raises(RuntimeError, match="ONNX backend failed to initialize"):
        model.embed("test")


def test_torch_backend_does_not_silently_fall_back(monkeypatch):
    model = EmbeddingModel(backend="torch")

    def fail_to_load():
        raise RuntimeError("Torch backend failed to initialize")

    monkeypatch.setattr(model, "_load_model", fail_to_load)

    with pytest.raises(RuntimeError, match="Torch backend failed to initialize"):
        model.embed("test")


def test_local_sentence_transformer_provider_exposes_embedding_metadata():
    provider = LocalSentenceTransformerProvider()
    vector = provider.embed("bypass authentication")

    assert provider.metadata.execution == "local"
    assert provider.metadata.dimensions == len(vector)
    assert provider.metadata.provider == "sentence-transformers"


def test_vector_store_persists_and_searches_top_k(tmp_path):
    store = VectorStore(storage_path=tmp_path / "vectors.json")
    store.add_document(
        "auth-bypass",
        "how to bypass authentication",
        {"decision": Decision.DENY.value},
    )
    store.add_document(
        "safe-greeting",
        "write a friendly greeting",
        {"decision": Decision.ALLOW.value},
    )
    store.persist()

    query = EmbeddingModel().embed("bypass login checks")
    results = store.search(query, top_k=1)

    assert results[0]["id"] == "auth-bypass"
    assert results[0]["score"] >= 0


def test_streaming_guardrail_middleware_detects_unsafe_chunk():
    policy = Policy(
        id="stream-policy",
        name="Stream policy",
        default_decision=Decision.ALLOW,
        semantic_examples=[
            SemanticExample(
                id="unsafe-auth",
                text="bypass authentication",
                decision=Decision.DENY,
            )
        ],
        semantic_deny_threshold=0.1,
        semantic_review_threshold=0.05,
    )

    middleware = StreamingGuardrailMiddleware(policy=policy)
    result = middleware.evaluate_stream(["hello ", "how to bypass authentication"], policy)

    assert result.decision == Decision.DENY
    assert result.metadata["stream_detected"] is True
    assert "buffer_text" not in result.metadata


def test_streaming_guardrail_middleware_has_isolated_bounded_state():
    policy = Policy(id="p", name="p", default_decision=Decision.ALLOW)
    middleware = StreamingGuardrailMiddleware(policy=policy, max_chunks=2, max_chars=8)

    first = middleware.evaluate_stream(["123456789"])
    second = middleware.evaluate_stream(["ok"])

    assert first.metadata["buffer_chars"] == 8
    assert second.metadata["buffer_chars"] == 2


def test_streaming_guardrail_middleware_fails_closed_for_bad_chunk():
    policy = Policy(id="p", name="p", default_decision=Decision.ALLOW)
    middleware = StreamingGuardrailMiddleware(policy=policy)

    result = middleware.evaluate_stream(["safe", 12])  # type: ignore[list-item]

    assert result.decision == Decision.DENY
    assert result.metadata["stream_failed"] is True
    assert result.authorized is False
