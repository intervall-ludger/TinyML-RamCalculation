import { quantizationTable, trainingMemory, trainingTotal } from "./memory.js";

export function buildReport(model, optimizer = "adam", mixedPrecision = false) {
  const training = trainingMemory(model.numParams, optimizer, mixedPrecision);
  return {
    model,
    quantRows: quantizationTable(model.numParams),
    training,
    trainingTotal: trainingTotal(training),
    // Browser parses weights-only files (no forward graph) -> no activation estimate.
    activationBytes: null,
  };
}

export function formatBytes(num) {
  for (const unit of ["B", "KB", "MB", "GB", "TB"]) {
    if (Math.abs(num) < 1024.0) return `${num.toFixed(2)} ${unit}`;
    num /= 1024.0;
  }
  return `${num.toFixed(2)} PB`;
}

export function formatInt(n) {
  return n.toLocaleString("en-US");
}
