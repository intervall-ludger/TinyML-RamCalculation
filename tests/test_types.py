from ramcalc.types import LoadedModel, TensorInfo, is_buffer_name


def test_tensor_num_params_and_bytes():
    t = TensorInfo("w", (8, 4), "float32")
    assert t.num_params == 32
    assert t.num_bytes == 128


def test_tensor_scalar_has_one_param():
    assert TensorInfo("scale", (), "float32").num_params == 1


def test_tensor_bytes_per_param_override_for_block_quant():
    t = TensorInfo("q", (32, 32), "q8_0", bytes_per_param=34 / 32)
    assert t.num_bytes == 1024 * (34 / 32)


def test_loaded_model_aggregates():
    m = LoadedModel(
        path="x",
        format="test",
        tensors=[
            TensorInfo("a", (100,), "float32"),
            TensorInfo("b", (10,), "float16"),
        ],
    )
    assert m.num_params == 110
    assert m.param_bytes == 100 * 4 + 10 * 2


def test_dominant_dtype_is_the_one_with_most_params():
    m = LoadedModel(
        path="x",
        format="test",
        tensors=[
            TensorInfo("big", (1000,), "float16"),
            TensorInfo("small", (1,), "float32"),
        ],
    )
    assert m.dominant_dtype == "float16"


def test_dominant_dtype_defaults_without_tensors():
    assert LoadedModel(path="x", format="test", tensors=[]).dominant_dtype == "float32"


def test_is_buffer_name_matches_running_stats_only():
    assert is_buffer_name("bn.running_mean")
    assert is_buffer_name("layer.1.running_var")
    assert is_buffer_name("bn.num_batches_tracked")
    assert not is_buffer_name("fc.weight")
    assert not is_buffer_name("attn.bias")  # ambiguous -> treated as parameter


def test_learnable_vs_buffer_split():
    m = LoadedModel(
        path="x",
        format="test",
        tensors=[
            TensorInfo("conv.weight", (16, 3, 3, 3), "float32"),
            TensorInfo("bn.running_mean", (16,), "float32"),
            TensorInfo("bn.running_var", (16,), "float32"),
            TensorInfo("bn.num_batches_tracked", (), "int64"),
        ],
    )
    assert m.buffer_params == 16 + 16 + 1
    assert m.learnable_params == 16 * 3 * 3 * 3
    assert m.buffer_bytes == 16 * 4 + 16 * 4 + 1 * 8
