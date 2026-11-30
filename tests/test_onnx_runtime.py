from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from guardrail_middleware.onnx_runtime import (
    QUANTIZED_MODEL_FILENAME,
    create_session_options,
    prepare_onnx_model,
)


@pytest.mark.parametrize("threads", [2, 4])
def test_session_options_pin_thread_count_and_full_graph_optimization(threads):
    options = create_session_options(threads)

    assert options.intra_op_num_threads == threads
    assert options.graph_optimization_level == ort.GraphOptimizationLevel.ORT_ENABLE_ALL


def test_float32_model_uses_the_standard_onnx_file():
    model_path, model_kwargs = prepare_onnx_model("model-id", quantize=False)

    assert model_path == "model-id"
    assert model_kwargs["file_name"] == "onnx/model.onnx"
    assert model_kwargs["provider"] == "CPUExecutionProvider"


def test_quantization_uses_a_separate_local_model_copy(tmp_path, monkeypatch):
    source_dir = tmp_path / "source-model"
    model_dir = source_dir / "onnx"
    model_dir.mkdir(parents=True)
    weights = numpy_helper.from_array(np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32), "weights")
    graph = helper.make_graph(
        [helper.make_node("MatMul", ["input", "weights"], ["output"])],
        "mini",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 2])],
        [weights],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    onnx.save(model, model_dir / "model.onnx")
    original_model = (model_dir / "model.onnx").read_bytes()
    monkeypatch.setenv("GUARDRYLE_ONNX_CACHE_DIR", str(tmp_path / "cache"))

    prepared_path, model_kwargs = prepare_onnx_model(str(source_dir), quantize=True)

    assert Path(prepared_path).is_dir()
    assert Path(prepared_path, "onnx", QUANTIZED_MODEL_FILENAME).is_file()
    assert model_kwargs["file_name"] == f"onnx/{QUANTIZED_MODEL_FILENAME}"
    assert model_kwargs["provider"] == "CPUExecutionProvider"
    assert (model_dir / "model.onnx").read_bytes() == original_model

    session = ort.InferenceSession(
        str(Path(prepared_path, "onnx", QUANTIZED_MODEL_FILENAME)),
        providers=["CPUExecutionProvider"],
    )
    result = session.run(None, {"input": np.array([[1.0, 1.0]], dtype=np.float32)})
    assert np.asarray(result[0]).shape == (1, 2)
