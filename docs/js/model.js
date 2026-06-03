// Mirror of src/ramcalc/types.py.
import { dtypeBytes } from "./memory.js";

const BUFFER_SUFFIXES = [".running_mean", ".running_var", ".num_batches_tracked"];

export function isBufferName(name) {
  return BUFFER_SUFFIXES.some((s) => name.endsWith(s));
}

function numParams(t) {
  return t.shape.length ? t.shape.reduce((a, b) => a * b, 1) : 1;
}

function numBytes(t) {
  const per = t.bytesPerParam ?? dtypeBytes(t.dtype);
  return numParams(t) * per;
}

// tensors: [{ name, shape, dtype, bytesPerParam? }]
export function makeModel(path, format, tensors, metadata = {}) {
  const total = tensors.reduce((a, t) => a + numParams(t), 0);
  const bufferParams = tensors
    .filter((t) => isBufferName(t.name))
    .reduce((a, t) => a + numParams(t), 0);
  const bufferBytes = tensors
    .filter((t) => isBufferName(t.name))
    .reduce((a, t) => a + numBytes(t), 0);

  const counts = {};
  for (const t of tensors) counts[t.dtype] = (counts[t.dtype] ?? 0) + numParams(t);
  const dominantDtype =
    Object.keys(counts).sort((a, b) => counts[b] - counts[a])[0] ?? "float32";

  return {
    path,
    format,
    tensors,
    metadata,
    numParams: total,
    paramBytes: tensors.reduce((a, t) => a + numBytes(t), 0),
    bufferParams,
    bufferBytes,
    learnableParams: total - bufferParams,
    dominantDtype,
  };
}
