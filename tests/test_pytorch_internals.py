from ramcalc.loaders.pytorch_loader import _TensorStub, _collect


def test_collect_flat_state_dict():
    obj = {"fc.weight": _TensorStub((8, 4), "float32")}
    out = []
    _collect(obj, "", out)
    assert [(t.name, t.shape, t.dtype) for t in out] == [("fc.weight", (8, 4), "float32")]


def test_collect_nested_checkpoint_prefixes_keys():
    obj = {"epoch": 5, "state_dict": {"conv.weight": _TensorStub((16, 3), "float16")}}
    out = []
    _collect(obj, "", out)
    assert out[0].name == "state_dict.conv.weight"
    assert out[0].dtype == "float16"


def test_collect_skips_non_tensor_leaves():
    obj = {"lr": 0.1, "steps": [1, 2, 3]}
    out = []
    _collect(obj, "", out)
    assert out == []
