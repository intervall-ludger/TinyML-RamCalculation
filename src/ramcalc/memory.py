from __future__ import annotations

from dataclasses import dataclass

# Canonical bytes per element. Quantized 4-bit weights pack two values per byte.
DTYPE_BYTES: dict[str, float] = {
    "float64": 8.0,
    "int64": 8.0,
    "uint64": 8.0,
    "float32": 4.0,
    "int32": 4.0,
    "uint32": 4.0,
    "bfloat16": 2.0,
    "float16": 2.0,
    "int16": 2.0,
    "uint16": 2.0,
    "float8": 1.0,
    "int8": 1.0,
    "uint8": 1.0,
    "bool": 1.0,
    "int4": 0.5,
    "uint4": 0.5,
}

_DTYPE_ALIASES: dict[str, str] = {
    "fp64": "float64",
    "double": "float64",
    "fp32": "float32",
    "float": "float32",
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "fp8": "float8",
    "f8_e4m3": "float8",
    "f8_e5m2": "float8",
    "q8_0": "int8",
}


def normalize_dtype(dtype: str) -> str:
    key = dtype.strip().lower()
    return _DTYPE_ALIASES.get(key, key)


def dtype_bytes(dtype: str) -> float:
    return DTYPE_BYTES[normalize_dtype(dtype)]


# Realistic bytes per weight for quantization schemes. 4-bit schemes carry
# block scales/zero-points, so they sit above the nominal 0.5 bytes (see README
# sources: bitsandbytes NF4, GGUF K-quants).
@dataclass(frozen=True)
class QuantScheme:
    name: str
    bytes_per_param: float
    note: str = ""


QUANT_SCHEMES: list[QuantScheme] = [
    QuantScheme("fp32", 4.0, "baseline · full precision"),
    QuantScheme("fp16 / bf16", 2.0, "half precision"),
    QuantScheme("int8", 1.0, "8-bit weights"),
    QuantScheme("int4", 0.5, "nominal 4-bit"),
    QuantScheme("nf4", 0.516, "bitsandbytes 4-bit + double quant"),
    QuantScheme("gptq / awq 4-bit", 0.55, "group scales, g=128"),
    QuantScheme("gguf q4_k_m", 0.57, "llama.cpp k-quant"),
    QuantScheme("gguf q8_0", 1.0, "llama.cpp 8-bit block"),
]


@dataclass(frozen=True)
class QuantRow:
    name: str
    bytes_per_param: float
    total_bytes: float
    saving_vs_fp32: float
    note: str


def quantization_table(num_params: int) -> list[QuantRow]:
    fp32_total = num_params * 4.0
    rows = []
    for scheme in QUANT_SCHEMES:
        total = num_params * scheme.bytes_per_param
        saving = 1.0 - total / fp32_total if fp32_total else 0.0
        rows.append(QuantRow(scheme.name, scheme.bytes_per_param, total, saving, scheme.note))
    return rows


# Optimizer state cost in bytes per parameter (states held in fp32).
OPTIMIZER_STATE_BYTES: dict[str, float] = {
    "none": 0.0,
    "sgd": 0.0,
    "sgd_momentum": 4.0,
    "rmsprop": 4.0,
    "adam": 8.0,
    "adamw": 8.0,
}


@dataclass(frozen=True)
class TrainingMemory:
    weights: float
    gradients: float
    optimizer: float
    master_copy: float

    @property
    def total(self) -> float:
        return self.weights + self.gradients + self.optimizer + self.master_copy


def training_memory(
    num_params: int,
    optimizer: str = "adam",
    mixed_precision: bool = False,
) -> TrainingMemory:
    """Per-block training memory (excluding activations) following the standard
    16-bytes/param rule for mixed-precision Adam."""
    opt = OPTIMIZER_STATE_BYTES[optimizer.lower()]
    if mixed_precision:
        # fp16 weights + fp16 grads + fp32 master copy, optimizer states fp32.
        return TrainingMemory(
            weights=num_params * 2.0,
            gradients=num_params * 2.0,
            optimizer=num_params * opt,
            master_copy=num_params * 4.0,
        )
    return TrainingMemory(
        weights=num_params * 4.0,
        gradients=num_params * 4.0,
        optimizer=num_params * opt,
        master_copy=0.0,
    )
