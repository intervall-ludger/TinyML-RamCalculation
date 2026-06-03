import { parseSafetensors } from "./safetensors.js";
import { buildReport, formatBytes, formatInt } from "./report.js";

const $ = (id) => document.getElementById(id);
const dropEl = $("drop");
const fileEl = $("file");
const errorEl = $("error");
const resultsEl = $("results");

let currentFile = null;
let hasBackend = false;
let requestSeq = 0;

// Probe for a local backend. When present, every format is analysed server-side
// (full Python engine + activations); otherwise only client-side safetensors.
async function detectBackend() {
  for (let attempt = 0; attempt < 2 && !hasBackend; attempt++) {
    try {
      const res = await fetch("/api/health", { cache: "no-store" });
      hasBackend = res.ok;
    } catch {
      await new Promise((r) => setTimeout(r, 300));
    }
  }
  if (hasBackend) {
    $("formats-hint").textContent =
      "Local backend connected — .safetensors, .pt, ONNX and GGUF supported.";
    $("shape-control").hidden = false;
  }
}

function detectFormat(name) {
  return name.slice(name.lastIndexOf(".") + 1).toLowerCase();
}

async function analyze() {
  if (!currentFile) return;
  errorEl.hidden = true;
  const optimizer = $("optimizer").value;
  const amp = $("amp").checked;
  const inputShape = $("input-shape").value.trim();
  const seq = ++requestSeq;

  try {
    const data = hasBackend
      ? await analyzeBackend(currentFile, optimizer, amp, inputShape)
      : await analyzeClient(currentFile, optimizer, amp);
    if (seq !== requestSeq) return; // a newer request superseded this one
    renderData(data.model, data.report);
  } catch (err) {
    if (seq === requestSeq) showError(err.message);
  }
}

async function analyzeBackend(file, optimizer, amp, inputShape) {
  const fd = new FormData();
  fd.append("file", file);
  fd.append("optimizer", optimizer);
  fd.append("mixed_precision", amp);
  if (inputShape) fd.append("input_shape", inputShape);
  const res = await fetch("/api/analyze", { method: "POST", body: fd });
  if (!res.ok) {
    const body = await res.json().catch(() => ({}));
    throw new Error(body.detail || `Backend error (${res.status})`);
  }
  return res.json();
}

async function analyzeClient(file, optimizer, amp) {
  if (detectFormat(file.name) !== "safetensors") {
    throw new Error(
      `'.${detectFormat(file.name)}' needs the local backend or CLI: uvx ramcalc ${file.name}`
    );
  }
  const model = parseSafetensors(await file.arrayBuffer(), file.name);
  const report = buildReport(model, optimizer, amp);
  return { model, report };
}

function showError(msg) {
  errorEl.textContent = msg;
  errorEl.hidden = false;
  resultsEl.hidden = true;
}

function renderData(model, report) {
  const sum = report.activationBytes ?? null;
  const peak = report.activationPeakBytes ?? null;
  const infAct = peak ?? sum; // inference reuses memory -> peak is the right number
  const int8 = report.quantRows.find((r) => r.name === "int8");
  const d = {
    sum,
    peak,
    inferenceTotal: model.paramBytes + (infAct ?? 0),
    trainingTotal: report.trainingTotal + (sum ?? 0),
    int8Weights: int8 ? int8.totalBytes : null,
  };

  let line =
    `<strong>${model.path}</strong>  format=${model.format}  ` +
    `params=<span class="green">${formatInt(model.numParams)}</span>`;
  if (model.bufferParams) {
    line +=
      ` (<span class="green">${formatInt(model.learnableParams)}</span> learnable ` +
      `+ <span class="magenta">${formatInt(model.bufferParams)}</span> buffers)`;
  }
  line += `  <span class="muted">dtype=${model.dominantDtype}</span>`;
  $("model-line").innerHTML = line;

  renderCards(model, report, d);
  renderSummary(model, report, d);
  renderQuant(report);
  renderDevices(report);
  resultsEl.hidden = false;
}

function card(label, value, sub) {
  return (
    `<div class="card"><div class="card-label">${label}</div>` +
    `<div class="card-value">${value}</div><div class="card-sub">${sub}</div></div>`
  );
}

function renderCards(model, report, d) {
  const wSub = d.int8Weights
    ? `${model.dominantDtype} · int8: ${formatBytes(d.int8Weights)}`
    : model.dominantDtype;
  const iSub =
    d.peak != null
      ? "weights + activation peak"
      : d.sum != null
        ? "weights + activations (no arena)"
        : "weights only — no graph";
  $("cards").innerHTML =
    card("Weights <span class='card-tag'>storage / flash</span>", formatBytes(model.paramBytes), wSub) +
    card("Inference RAM", formatBytes(d.inferenceTotal), iSub) +
    card("Training RAM", formatBytes(d.trainingTotal), "weights + grads + optimizer + activations");
}

function deviceVerdict(d) {
  if (!d.ramKnown) {
    const w = d.schemes.find((s) => s.flashOk);
    if (!w) return { cls: "bad", text: "✗ flash", note: "weights too big for flash" };
    const tag = w.name === "fp32" ? "fit" : `need ${w.name}`;
    return { cls: "warn", text: `weights ${tag}`, note: "RAM unknown — use ONNX for arena" };
  }
  const best = d.schemes.find((s) => s.fits);
  if (!best) {
    const int4 = d.schemes[d.schemes.length - 1];
    return { cls: "bad", text: "✗", note: `too big even at int4 (${int4.ramOk ? "flash" : "RAM"})` };
  }
  if (best.name === "fp32") return { cls: "ok", text: "✓ fp32", note: "fits as-is" };
  const cls = best.name === "fp16" ? "ok" : "warn";
  return { cls, text: `✓ ${best.name}`, note: `needs ${best.name} quantization` };
}

function renderDevices(report) {
  const devices = report.devices;
  const section = $("device-section");
  if (!devices || !devices.length) {
    section.hidden = true;
    return;
  }
  section.hidden = false;
  $("devices").innerHTML =
    "<tr><th>Device</th><th class='num'>RAM</th><th class='num'>Flash</th>" +
    "<th>Verdict</th><th>Note</th></tr>" +
    devices
      .map((d) => {
        const v = deviceVerdict(d);
        const ram = `${d.sramKb} KB${d.psramKb ? ` +${d.psramKb / 1024}M` : ""}`;
        return (
          `<tr><td>${d.name}</td><td class="num">${ram}</td>` +
          `<td class="num">${formatBytes(d.flashKb * 1024)}</td>` +
          `<td class="verdict ${v.cls}">${v.text}</td><td class="note">${v.note}</td></tr>`
        );
      })
      .join("");
}

function renderSummary(model, report, d) {
  const t = report.training;
  const shape = report.inputShape ? report.inputShape.join(",") : "batch=1";
  const rows = [];

  rows.push(["section", "Weights — storage / flash", ""]);
  rows.push(["", "Parameters (stored)", formatBytes(model.paramBytes)]);
  if (model.bufferParams) {
    rows.push(["sub", "├─ learnable", formatBytes(model.paramBytes - model.bufferBytes)]);
    rows.push(["sub", "└─ buffers (running stats)", formatBytes(model.bufferBytes)]);
  }

  rows.push(["section", "Inference — RAM at runtime", ""]);
  if (d.peak != null) {
    rows.push(["", "Activation peak (arena)", formatBytes(d.peak)]);
  } else if (d.sum != null) {
    rows.push(["muted", "Activation peak", "no arena — needs ONNX graph"]);
  } else {
    rows.push(["muted", "Activations", "n/a (weights-only file)"]);
  }
  rows.push(["total", "Inference total", formatBytes(d.inferenceTotal)]);

  rows.push(["section", "Training — RAM", ""]);
  if (d.sum != null) {
    rows.push(["", `Activations (forward sum, ${shape})`, formatBytes(d.sum)]);
  }
  rows.push(["", "Gradients", formatBytes(t.gradients)]);
  rows.push(["", "Optimizer", formatBytes(t.optimizer)]);
  if (t.masterCopy) rows.push(["", "fp32 master copy", formatBytes(t.masterCopy)]);
  rows.push(["total", "Training total", formatBytes(d.trainingTotal)]);

  $("summary").innerHTML =
    "<tr><th>Component</th><th class='num'>Size</th></tr>" +
    rows
      .map(([cls, label, size]) => {
        if (cls === "section") return `<tr class="section"><td colspan="2">${label}</td></tr>`;
        const c = cls ? ` class="${cls}"` : "";
        return `<tr${c}><td>${label}</td><td class="num">${size}</td></tr>`;
      })
      .join("");
}

function renderQuant(report) {
  $("quant").innerHTML =
    "<tr><th>Scheme</th><th class='num'>Bytes/param</th><th class='num'>Total</th>" +
    "<th class='num'>Saving vs fp32</th><th>Note</th></tr>" +
    report.quantRows
      .map(
        (r) =>
          `<tr><td>${r.name}</td><td class="num">${r.bytesPerParam}</td>` +
          `<td class="num">${formatBytes(r.totalBytes)}</td>` +
          `<td class="num">${(r.savingVsFp32 * 100).toFixed(1)}%</td>` +
          `<td class="note">${r.note}</td></tr>`
      )
      .join("");
}

function loadFile(file) {
  currentFile = file;
  analyze();
}

// --- wiring ---
$("browse").addEventListener("click", () => fileEl.click());
fileEl.addEventListener("change", () => fileEl.files[0] && loadFile(fileEl.files[0]));
$("optimizer").addEventListener("change", analyze);
$("amp").addEventListener("change", analyze);
$("input-shape").addEventListener("change", analyze);

dropEl.addEventListener("dragover", (e) => {
  e.preventDefault();
  dropEl.classList.add("dragover");
});
dropEl.addEventListener("dragleave", () => dropEl.classList.remove("dragover"));
dropEl.addEventListener("drop", (e) => {
  e.preventDefault();
  dropEl.classList.remove("dragover");
  if (e.dataTransfer.files[0]) loadFile(e.dataTransfer.files[0]);
});

detectBackend();
