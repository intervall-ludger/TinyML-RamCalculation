import pytest

from ramcalc.loaders import detect_format, load_model


def test_safetensors(safetensors_file):
    m = load_model(safetensors_file)
    assert m.format == "safetensors"
    assert m.num_params == 8 * 4 + 8 + 2 * 8
    shapes = {t.name: t.shape for t in m.tensors}
    assert shapes["fc.weight"] == (8, 4)
    assert next(t.dtype for t in m.tensors if t.name == "head.weight") == "float16"


def test_pytorch_state_dict(pt_file):
    m = load_model(pt_file)
    assert m.format == "pytorch"
    assert m.num_params == 8 * 4 + 8 + 2 * 8
    assert m.activation_provider is None  # plain state_dict -> no graph


def test_gguf_block_quant_bytes(gguf_file):
    m = load_model(gguf_file)
    assert m.format == "gguf"
    q = next(t for t in m.tensors if t.name == "q.weight")
    # Q8_0 stores 34 bytes per 32-value block -> 1.0625 bytes/param.
    assert q.bytes_per_param == 34 / 32


def test_onnx_with_activation_provider(onnx_file):
    m = load_model(onnx_file)
    assert m.format == "onnx"
    assert m.num_params == 4 * 8
    assert m.activation_provider is not None
    assert m.activation_provider((1, 8)) > 0


def test_detect_format_by_extension(tmp_path):
    p = tmp_path / "weights.safetensors"
    p.write_bytes(b"\x00")
    assert detect_format(p) == ".safetensors"


def test_detect_format_by_magic_bytes(gguf_file, pt_file):
    # gguf magic and torch zip magic are detected without relying on extension.
    assert detect_format(gguf_file) == ".gguf"
    assert detect_format(pt_file) == ".pt"


def test_detect_format_unknown_raises(tmp_path):
    p = tmp_path / "mystery.dat"
    p.write_bytes(b"not a model")
    with pytest.raises(ValueError, match="Cannot detect"):
        detect_format(p)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_model(tmp_path / "nope.safetensors")
