from __future__ import annotations

from math import prod
from pathlib import Path

from ..types import LoadedModel, TensorInfo


def _require_gguf():
    try:
        import gguf
    except ImportError as exc:
        raise ImportError("GGUF support needs 'gguf'. Install with: uv pip install gguf") from exc
    return gguf


def load(path: Path) -> LoadedModel:
    gguf = _require_gguf()
    reader = gguf.GGUFReader(str(path))

    block_sizes = gguf.GGML_QUANT_SIZES  # type -> (block_size, type_size_bytes)
    tensors = []
    for t in reader.tensors:
        shape = tuple(int(d) for d in reversed(t.shape))  # gguf stores dims reversed
        n_elements = prod(shape) if shape else 0
        block_size, type_size = block_sizes[t.tensor_type]
        # Effective bytes per element for the (possibly block-quantized) tensor.
        bpp = type_size / block_size if block_size else float(type_size)
        tensors.append(
            TensorInfo(
                name=t.name,
                shape=shape,
                dtype=t.tensor_type.name.lower(),
                bytes_per_param=bpp,
            )
        )

    arch = reader.fields.get("general.architecture")
    metadata = {}
    if arch is not None:
        metadata["architecture"] = str(bytes(arch.parts[arch.data[0]]), "utf-8")

    return LoadedModel(path=str(path), format="gguf", tensors=tensors, metadata=metadata)
