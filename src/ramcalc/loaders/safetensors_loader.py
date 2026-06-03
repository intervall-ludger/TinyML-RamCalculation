from __future__ import annotations

import json
import struct
from pathlib import Path

from ..types import LoadedModel, TensorInfo

# safetensors dtype codes -> canonical names.
_DTYPES = {
    "F64": "float64",
    "F32": "float32",
    "F16": "float16",
    "BF16": "bfloat16",
    "F8_E4M3": "float8",
    "F8_E5M2": "float8",
    "I64": "int64",
    "I32": "int32",
    "I16": "int16",
    "I8": "int8",
    "U8": "uint8",
    "BOOL": "bool",
}


def load(path: Path) -> LoadedModel:
    """Parse only the safetensors JSON header (first 8 bytes = header length).
    The raw tensor bytes are never read."""
    with path.open("rb") as fh:
        (header_len,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(header_len))

    tensors = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        tensors.append(
            TensorInfo(
                name=name,
                shape=tuple(info["shape"]),
                dtype=_DTYPES[info["dtype"]],
            )
        )

    metadata = header.get("__metadata__", {})
    return LoadedModel(path=str(path), format="safetensors", tensors=tensors, metadata=metadata)
