// Mirror of src/ramcalc/memory.py — keep the two in sync.

export const DTYPE_BYTES = {
  float64: 8.0, int64: 8.0, uint64: 8.0,
  float32: 4.0, int32: 4.0, uint32: 4.0,
  bfloat16: 2.0, float16: 2.0, int16: 2.0, uint16: 2.0,
  float8: 1.0, int8: 1.0, uint8: 1.0, bool: 1.0,
  int4: 0.5, uint4: 0.5,
};

const DTYPE_ALIASES = {
  fp64: "float64", double: "float64", fp32: "float32", float: "float32",
  fp16: "float16", half: "float16", bf16: "bfloat16", fp8: "float8",
  f8_e4m3: "float8", f8_e5m2: "float8", q8_0: "int8",
};

export function normalizeDtype(dtype) {
  const key = dtype.trim().toLowerCase();
  return DTYPE_ALIASES[key] ?? key;
}

export function dtypeBytes(dtype) {
  return DTYPE_BYTES[normalizeDtype(dtype)];
}

// Realistic bytes per weight including block-scale overhead.
export const QUANT_SCHEMES = [
  { name: "fp32", bytesPerParam: 4.0, note: "baseline · full precision" },
  { name: "fp16 / bf16", bytesPerParam: 2.0, note: "half precision" },
  { name: "int8", bytesPerParam: 1.0, note: "8-bit weights" },
  { name: "int4", bytesPerParam: 0.5, note: "nominal 4-bit" },
  { name: "nf4", bytesPerParam: 0.516, note: "bitsandbytes 4-bit + double quant" },
  { name: "gptq / awq 4-bit", bytesPerParam: 0.55, note: "group scales, g=128" },
  { name: "gguf q4_k_m", bytesPerParam: 0.57, note: "llama.cpp k-quant" },
  { name: "gguf q8_0", bytesPerParam: 1.0, note: "llama.cpp 8-bit block" },
];

export function quantizationTable(numParams) {
  const fp32Total = numParams * 4.0;
  return QUANT_SCHEMES.map((s) => {
    const total = numParams * s.bytesPerParam;
    return {
      name: s.name,
      bytesPerParam: s.bytesPerParam,
      totalBytes: total,
      savingVsFp32: fp32Total ? 1.0 - total / fp32Total : 0.0,
      note: s.note,
    };
  });
}

export const OPTIMIZER_STATE_BYTES = {
  none: 0.0, sgd: 0.0, sgd_momentum: 4.0, rmsprop: 4.0, adam: 8.0, adamw: 8.0,
};

export function trainingMemory(numParams, optimizer = "adam", mixedPrecision = false) {
  const opt = OPTIMIZER_STATE_BYTES[optimizer.toLowerCase()];
  if (mixedPrecision) {
    return {
      weights: numParams * 2.0,
      gradients: numParams * 2.0,
      optimizer: numParams * opt,
      masterCopy: numParams * 4.0,
    };
  }
  return {
    weights: numParams * 4.0,
    gradients: numParams * 4.0,
    optimizer: numParams * opt,
    masterCopy: 0.0,
  };
}

export function trainingTotal(t) {
  return t.weights + t.gradients + t.optimizer + t.masterCopy;
}
