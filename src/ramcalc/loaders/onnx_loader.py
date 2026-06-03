from __future__ import annotations

from math import prod
from pathlib import Path

from ..memory import DTYPE_BYTES
from ..types import LoadedModel, TensorInfo

# onnx TensorProto.DataType -> canonical name.
_ONNX_DTYPES = {
    1: "float32",
    2: "uint8",
    3: "int8",
    4: "uint16",
    5: "int16",
    6: "int32",
    7: "int64",
    9: "bool",
    10: "float16",
    11: "float64",
    12: "uint32",
    13: "uint64",
    16: "bfloat16",
    17: "float8",
    18: "float8",
    19: "float8",
    20: "float8",
    21: "uint4",
    22: "int4",
}


def _require_onnx():
    try:
        import onnx
    except ImportError as exc:
        raise ImportError("ONNX support needs 'onnx'. Install with: uv pip install onnx") from exc
    return onnx


def _make_activation_provider(onnx, model):
    """Estimate forward activation bytes by summing intermediate tensor element
    counts via shape inference (fp32 assumed). Symbolic dims use the batch."""

    def provider(input_shape: tuple[int, ...]) -> float:
        batch = input_shape[0] if input_shape else 1
        inferred = onnx.shape_inference.infer_shapes(model)
        total_elems = 0
        for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
            dims = []
            for d in vi.type.tensor_type.shape.dim:
                if d.HasField("dim_value"):
                    dims.append(d.dim_value)
                else:
                    dims.append(batch)
            if dims:
                total_elems += prod(dims)
        return total_elems * 4.0

    return provider


def _tensor_dims(vi, batch: int) -> list[int]:
    dims = []
    for d in vi.type.tensor_type.shape.dim:
        dims.append(d.dim_value if d.HasField("dim_value") else batch)
    return dims


def _make_peak_provider(onnx, model):
    """Peak of simultaneously-live activation tensors via liveness analysis over
    the graph — the size a TFLite-Micro-style arena needs (weights excluded)."""

    def provider(input_shape: tuple[int, ...]) -> float:
        batch = input_shape[0] if input_shape else 1
        graph = onnx.shape_inference.infer_shapes(model).graph
        initializers = {init.name for init in graph.initializer}

        sizes: dict[str, float] = {}
        for vi in list(graph.value_info) + list(graph.input) + list(graph.output):
            if vi.name in initializers:
                continue
            dims = _tensor_dims(vi, batch)
            dtype = _ONNX_DTYPES.get(vi.type.tensor_type.elem_type, "float32")
            sizes[vi.name] = (prod(dims) if dims else 1) * DTYPE_BYTES[dtype]

        nodes = list(graph.node)
        output_names = {o.name for o in graph.output}
        last_use: dict[str, int] = {}
        for i, node in enumerate(nodes):
            for inp in node.input:
                if inp in sizes:
                    last_use[inp] = i
        for name in output_names:
            if name in sizes:
                last_use[name] = len(nodes)  # outputs live to the end

        live = {
            vi.name: sizes[vi.name]
            for vi in graph.input
            if vi.name in sizes and vi.name not in initializers
        }
        peak = sum(live.values())
        for i, node in enumerate(nodes):
            for out in node.output:
                if out in sizes:
                    live[out] = sizes[out]
            peak = max(peak, sum(live.values()))
            for inp in node.input:
                if last_use.get(inp) == i and inp not in output_names:
                    live.pop(inp, None)
        return float(peak)

    return provider


def load(path: Path) -> LoadedModel:
    onnx = _require_onnx()
    model = onnx.load(str(path), load_external_data=False)

    tensors = [
        TensorInfo(
            name=init.name,
            shape=tuple(init.dims),
            dtype=_ONNX_DTYPES.get(init.data_type, "float32"),
        )
        for init in model.graph.initializer
    ]

    return LoadedModel(
        path=str(path),
        format="onnx",
        tensors=tensors,
        metadata={"opset": [f"{o.domain or 'ai.onnx'}:{o.version}" for o in model.opset_import]},
        activation_provider=_make_activation_provider(onnx, model),
        activation_peak_provider=_make_peak_provider(onnx, model),
    )
