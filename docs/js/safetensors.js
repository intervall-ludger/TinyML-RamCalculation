// Parse only the safetensors header (first 8 bytes = JSON length). Mirrors
// src/ramcalc/loaders/safetensors_loader.py. The raw tensor bytes are skipped.
import { makeModel } from "./model.js";

const DTYPES = {
  F64: "float64", F32: "float32", F16: "float16", BF16: "bfloat16",
  F8_E4M3: "float8", F8_E5M2: "float8",
  I64: "int64", I32: "int32", I16: "int16", I8: "int8", U8: "uint8", BOOL: "bool",
};

export function parseSafetensors(buffer, path = "model.safetensors") {
  const view = new DataView(buffer);
  const headerLen = Number(view.getBigUint64(0, true));
  const headerBytes = new Uint8Array(buffer, 8, headerLen);
  const header = JSON.parse(new TextDecoder().decode(headerBytes));

  const tensors = [];
  for (const [name, info] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    tensors.push({ name, shape: info.shape, dtype: DTYPES[info.dtype] });
  }
  return makeModel(path, "safetensors", tensors, header.__metadata__ ?? {});
}
