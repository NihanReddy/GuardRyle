from __future__ import annotations

import os
import re
import shutil
import uuid
from pathlib import Path
from typing import Any


QUANTIZED_MODEL_FILENAME = "model_guardryle_int8.onnx"


def create_session_options(intra_op_num_threads: int = 4) -> Any:
    if intra_op_num_threads <= 0:
        raise ValueError("ONNX Runtime intra-op thread count must be positive.")

    try:
        import onnxruntime as ort
    except ImportError as error:
        raise RuntimeError("ONNX Runtime is required for the ONNX backend.") from error

    options = ort.SessionOptions()
    options.intra_op_num_threads = intra_op_num_threads
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return options


def _cache_root() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return Path(os.environ.get("GUARDRYLE_ONNX_CACHE_DIR", base / "GuardRyle" / "onnx"))


def _link_or_copy(source: str, destination: str) -> str:
    if Path(destination).exists():
        return destination
    try:
        os.link(source, destination)
    except OSError:
        shutil.copy2(source, destination)
    return destination


def _resolve_snapshot(model_name_or_path: str) -> Path:
    local_path = Path(model_name_or_path)
    if local_path.is_dir():
        return local_path.resolve()

    try:
        from huggingface_hub import snapshot_download
    except ImportError as error:
        raise RuntimeError(
            "huggingface-hub is required to prepare a quantized ONNX model."
        ) from error
    return Path(
        snapshot_download(
            repo_id=model_name_or_path,
            allow_patterns=[
                "*.json",
                "*.txt",
                "*.model",
                "1_Pooling/*",
                "onnx/model.onnx",
                "onnx/*.onnx_data",
            ],
        )
    )


def prepare_onnx_model(
    model_name_or_path: str,
    *,
    quantize: bool,
    intra_op_num_threads: int = 4,
) -> tuple[str, dict[str, Any]]:
    """Prepare a local model copy and CPU session options for Sentence Transformers."""
    model_kwargs: dict[str, Any] = {
        "provider": "CPUExecutionProvider",
        "session_options": create_session_options(intra_op_num_threads),
        "file_name": "onnx/model.onnx",
    }
    if not quantize:
        return model_name_or_path, model_kwargs

    source_dir = _resolve_snapshot(model_name_or_path)
    source_model = source_dir / "onnx" / "model.onnx"
    if not source_model.is_file():
        raise FileNotFoundError(f"Expected ONNX model file was not found: {source_model}")

    source_signature = source_model.stat()
    model_id = (
        f"{source_dir.name}-{source_signature.st_size}-{source_signature.st_mtime_ns}"
    )
    model_identifier = source_dir.name if Path(model_name_or_path).is_dir() else model_name_or_path
    model_slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model_identifier.strip("/\\"))
    cache_dir = _cache_root() / model_slug / model_id
    model_dir = cache_dir
    quantized_model = model_dir / "onnx" / QUANTIZED_MODEL_FILENAME

    if not quantized_model.is_file():
        model_dir.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            source_dir,
            model_dir,
            dirs_exist_ok=True,
            copy_function=_link_or_copy,
        )
        quantized_model.parent.mkdir(parents=True, exist_ok=True)
        temporary_model = quantized_model.with_name(
            f".{quantized_model.stem}.{uuid.uuid4().hex}.onnx"
        )
        try:
            from onnxruntime.quantization import QuantType, quantize_dynamic

            quantize_dynamic(
                str(source_model),
                str(temporary_model),
                weight_type=QuantType.QInt8,
                per_channel=True,
                op_types_to_quantize=["MatMul", "Gemm"],
            )
            os.replace(temporary_model, quantized_model)
        finally:
            temporary_model.unlink(missing_ok=True)

    relative_model = Path("onnx") / QUANTIZED_MODEL_FILENAME
    model_kwargs["file_name"] = relative_model.as_posix()
    return str(model_dir), model_kwargs
