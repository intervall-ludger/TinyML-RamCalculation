from __future__ import annotations

from dataclasses import dataclass, field
from math import prod
from typing import Any, Callable

from .memory import dtype_bytes

# Non-learnable buffers stored inside a state_dict. Only the unambiguous running
# statistics (BatchNorm/InstanceNorm) are matched — they are the common case and
# cannot be confused with a real weight named ".bias".
_BUFFER_SUFFIXES = (".running_mean", ".running_var", ".num_batches_tracked")


def is_buffer_name(name: str) -> bool:
    return name.endswith(_BUFFER_SUFFIXES)


@dataclass(frozen=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    dtype: str
    # Effective stored bytes per element, used for block-quantized formats
    # (GGUF) where storage is not a plain dtype size.
    bytes_per_param: float | None = None

    @property
    def num_params(self) -> int:
        return prod(self.shape) if self.shape else 1

    @property
    def num_bytes(self) -> float:
        per = self.bytes_per_param if self.bytes_per_param is not None else dtype_bytes(self.dtype)
        return self.num_params * per


@dataclass
class LoadedModel:
    path: str
    format: str
    tensors: list[TensorInfo]
    metadata: dict[str, Any] = field(default_factory=dict)
    # Set by loaders that can reconstruct the forward graph (onnx, torchscript,
    # fully-pickled torch model). Used for activation-memory estimation.
    activation_provider: Callable[[tuple[int, ...]], float] | None = None
    # Peak of simultaneously-live activation tensors (the on-device arena size),
    # available only when the full graph is known (onnx).
    activation_peak_provider: Callable[[tuple[int, ...]], float] | None = None

    @property
    def num_params(self) -> int:
        return sum(t.num_params for t in self.tensors)

    @property
    def param_bytes(self) -> float:
        return sum(t.num_bytes for t in self.tensors)

    @property
    def buffer_params(self) -> int:
        return sum(t.num_params for t in self.tensors if is_buffer_name(t.name))

    @property
    def learnable_params(self) -> int:
        return self.num_params - self.buffer_params

    @property
    def buffer_bytes(self) -> float:
        return sum(t.num_bytes for t in self.tensors if is_buffer_name(t.name))

    @property
    def dominant_dtype(self) -> str:
        if not self.tensors:
            return "float32"
        counts: dict[str, int] = {}
        for t in self.tensors:
            counts[t.dtype] = counts.get(t.dtype, 0) + t.num_params
        return max(counts, key=counts.get)
