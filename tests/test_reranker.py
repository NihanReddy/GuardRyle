from types import SimpleNamespace

import pytest

from guardrail_middleware.reranker import CrossEncoderReranker


class FakeCrossEncoder:
    def __init__(self):
        self.model = SimpleNamespace(
            config=SimpleNamespace(
                id2label={0: "neutral", 1: "contradiction", 2: "entailment"}
            )
        )
        self.pairs = []
        self.predict_calls = 0

    def predict(self, pairs, **kwargs):
        self.predict_calls += 1
        self.pairs = pairs
        return [[10_000.0, 9_999.0, 10_001.0] for _ in pairs]


def test_entailment_probabilities_use_label_mapping_and_stable_softmax():
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker()
    reranker._model = model

    scores = reranker.entailment_probabilities(
        [("premise one", "hypothesis one"), ("premise two", "hypothesis two")]
    )

    assert model.pairs == [
        ("premise one", "hypothesis one"),
        ("premise two", "hypothesis two"),
    ]
    assert scores == pytest.approx([0.6652409557748218, 0.6652409557748218])
    assert model.predict_calls == 1


def test_nli_probabilities_batch_pairs_and_return_contradiction_probability():
    model = FakeCrossEncoder()
    reranker = CrossEncoderReranker()
    reranker._model = model

    scores = reranker.nli_probabilities(
        [("chunk one", "hypothesis one"), ("chunk two", "hypothesis two")]
    )

    assert model.predict_calls == 1
    assert len(model.pairs) == 2
    assert [score[0] for score in scores] == pytest.approx([0.6652409558] * 2)
    assert [score[1] for score in scores] == pytest.approx([0.0900305732] * 2)


def test_cross_encoder_model_is_created_with_limited_max_length(monkeypatch):
    import sys

    received = {}

    class FakeCrossEncoderConstructor:
        def __init__(self, model_name, **kwargs):
            received["model_name"] = model_name
            received.update(kwargs)

    monkeypatch.setitem(
        sys.modules,
        "sentence_transformers",
        SimpleNamespace(CrossEncoder=FakeCrossEncoderConstructor),
    )
    monkeypatch.setattr(
        "guardrail_middleware.reranker.prepare_onnx_model",
        lambda model_path, **kwargs: (model_path, {"session_options": "configured"}),
    )

    CrossEncoderReranker(onnx_intra_op_num_threads=4)._load_model()

    assert received["max_length"] == 192
    assert received["model_kwargs"] == {"session_options": "configured"}


def test_reranker_rejects_hypotheses_that_cannot_fit_without_truncation():
    class Tokenizer:
        def encode(self, text, add_special_tokens=False):
            return list(range(len(text.split())))

        def num_special_tokens_to_add(self, pair=True):
            return 3

    model = SimpleNamespace(tokenizer=Tokenizer())
    reranker = CrossEncoderReranker()

    with pytest.raises(ValueError, match="preserve without truncation"):
        reranker._validate_hypotheses_fit(
            model,
            [("short premise", "hypothesis " * 100)],
        )
