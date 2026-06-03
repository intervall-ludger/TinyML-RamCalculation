from __future__ import annotations

import pickle
import zipfile
from pathlib import Path

from ..log import get_logger
from ..types import LoadedModel, TensorInfo

logger = get_logger(__name__)

# torch storage class name -> canonical dtype.
_STORAGE_DTYPES = {
    "DoubleStorage": "float64",
    "FloatStorage": "float32",
    "HalfStorage": "float16",
    "BFloat16Storage": "bfloat16",
    "LongStorage": "int64",
    "IntStorage": "int32",
    "ShortStorage": "int16",
    "CharStorage": "int8",
    "ByteStorage": "uint8",
    "BoolStorage": "bool",
    "Float8_e4m3fnStorage": "float8",
    "Float8_e5m2Storage": "float8",
}


class _TensorStub:
    __slots__ = ("shape", "dtype")

    def __init__(self, shape: tuple[int, ...], dtype: str):
        self.shape = shape
        self.dtype = dtype


class _StorageStub:
    __slots__ = ("dtype",)

    def __init__(self, dtype: str):
        self.dtype = dtype


class _Ignore:
    """Inert stub type for any global we do not care about. Returned as a class
    so pickle's NEWOBJ/REDUCE opcodes have a real type to instantiate, while all
    behaviour is swallowed (no real code runs)."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Ignore()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, value):
        pass


def _rebuild_tensor(storage, storage_offset, size, stride, *rest) -> _TensorStub:
    dtype = getattr(storage, "dtype", "float32")
    return _TensorStub(tuple(int(s) for s in size), dtype)


def _rebuild_parameter(data, *rest):
    return data


class _SafeUnpickler(pickle.Unpickler):
    """Reads tensor shapes/dtypes without importing torch or executing model
    code. Unknown globals resolve to inert stubs, never real classes."""

    def find_class(self, module: str, name: str):
        if name in _STORAGE_DTYPES:
            return type(name, (), {"dtype": _STORAGE_DTYPES[name]})
        if name in ("_rebuild_tensor_v2", "_rebuild_tensor"):
            return _rebuild_tensor
        if name in ("_rebuild_parameter", "_rebuild_parameter_with_state"):
            return _rebuild_parameter
        if name == "OrderedDict":
            from collections import OrderedDict

            return OrderedDict
        return _Ignore

    def persistent_load(self, pid):
        # pid = ('storage', storage_type, key, location, numel)
        if isinstance(pid, tuple) and len(pid) >= 2:
            return _StorageStub(getattr(pid[1], "dtype", "float32"))
        return _StorageStub("float32")


def _collect(obj, prefix: str, out: list[TensorInfo]) -> None:
    if isinstance(obj, _TensorStub):
        out.append(TensorInfo(prefix or "tensor", obj.shape, obj.dtype))
    elif isinstance(obj, dict):
        for key, value in obj.items():
            _collect(value, f"{prefix}.{key}" if prefix else str(key), out)
    elif isinstance(obj, (list, tuple)):
        for i, value in enumerate(obj):
            _collect(value, f"{prefix}.{i}" if prefix else str(i), out)


def _read_pickle_bytes(path: Path) -> tuple[bytes, dict]:
    """Return the data.pkl bytes and metadata. Handles modern zip-format .pt
    and legacy raw-pickle .pt."""
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as zf:
            names = zf.namelist()
            pkl_name = next((n for n in names if n.endswith("data.pkl")), None)
            if pkl_name is None:
                raise ValueError(f"{path.name}: zip archive has no data.pkl")
            is_torchscript = any(n.endswith("constants.pkl") or "/code/" in n for n in names)
            return zf.read(pkl_name), {"container": "zip", "torchscript": is_torchscript}
    return path.read_bytes(), {"container": "legacy-pickle", "torchscript": False}


def load(path: Path) -> LoadedModel:
    raw, metadata = _read_pickle_bytes(path)
    import io

    try:
        obj = _SafeUnpickler(io.BytesIO(raw)).load()
    except Exception as exc:
        raise ValueError(
            f"{path.name}: failed to parse pickle metadata ({exc}). "
            "Fully-serialized or unusual checkpoints may need the 'torch' extra."
        ) from exc

    tensors: list[TensorInfo] = []
    _collect(obj, "", tensors)

    # TorchScript keeps weights in a separate constants table, not in data.pkl,
    # so the pickle walk finds nothing. Fall back to torch (optional extra).
    if not tensors and metadata.get("torchscript"):
        tensors = _torchscript_tensors(path)

    if not tensors:
        raise ValueError(f"{path.name}: no tensors found in checkpoint")

    return LoadedModel(path=str(path), format="pytorch", tensors=tensors, metadata=metadata)


_TORCH_DTYPES = {
    "torch.float64": "float64",
    "torch.float32": "float32",
    "torch.float16": "float16",
    "torch.bfloat16": "bfloat16",
    "torch.int64": "int64",
    "torch.int32": "int32",
    "torch.int16": "int16",
    "torch.int8": "int8",
    "torch.uint8": "uint8",
    "torch.bool": "bool",
}


def _torchscript_tensors(path: Path) -> list[TensorInfo]:
    try:
        import torch
    except ImportError as exc:
        raise ValueError(
            f"{path.name}: TorchScript model needs the 'torch' extra (uv pip install torch)"
        ) from exc
    module = torch.jit.load(str(path), map_location="cpu")
    seen: dict[str, TensorInfo] = {}
    for name, p in list(module.named_parameters()) + list(module.named_buffers()):
        seen[name] = TensorInfo(name, tuple(p.shape), _TORCH_DTYPES.get(str(p.dtype), "float32"))
    return list(seen.values())
