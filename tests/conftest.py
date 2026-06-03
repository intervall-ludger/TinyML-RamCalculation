from pathlib import Path

import numpy as np
import pytest

DATA = Path(__file__).parent / "data"


@pytest.fixture
def safetensors_file(tmp_path):
    from safetensors.numpy import save_file

    path = tmp_path / "m.safetensors"
    save_file(
        {
            "fc.weight": np.zeros((8, 4), dtype=np.float32),
            "fc.bias": np.zeros((8,), dtype=np.float32),
            "head.weight": np.zeros((2, 8), dtype=np.float16),
        },
        str(path),
    )
    return path


@pytest.fixture
def gguf_file(tmp_path):
    import gguf
    from gguf import GGMLQuantizationType, GGUFWriter

    path = tmp_path / "m.gguf"
    w = GGUFWriter(str(path), arch="llama")
    w.add_tensor("a.weight", np.zeros((16, 16), dtype=np.float16))
    w.add_tensor("a.bias", np.zeros((16,), dtype=np.float32))
    w.add_tensor("q.weight", np.zeros((8, 68), dtype=np.uint8), raw_dtype=GGMLQuantizationType.Q8_0)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return path


@pytest.fixture
def onnx_file(tmp_path):
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    path = tmp_path / "m.onnx"
    weight = numpy_helper.from_array(np.zeros((4, 8), dtype=np.float32), name="w")
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 8])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 4])
    node = helper.make_node("Gemm", ["input", "w"], ["output"], transB=1)
    graph = helper.make_graph([node], "g", [inp], [out], initializer=[weight])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    onnx.save(model, str(path))
    return path


@pytest.fixture
def pt_file():
    return DATA / "tiny_state.pt"


@pytest.fixture
def torchscript_file():
    return DATA / "tiny_scripted.pt"


def has_torch() -> bool:
    try:
        import torch  # noqa: F401

        return True
    except ImportError:
        return False


requires_torch = pytest.mark.skipif(not has_torch(), reason="needs the 'torch' extra")
