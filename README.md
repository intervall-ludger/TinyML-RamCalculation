# ramcalc

> 🚧 **Work in progress** — APIs, output and numbers may still change.

Estimate the RAM a neural network needs from its weights file, see how much
quantization saves, and answer the TinyML question directly: **will this model
fit on an ESP32 (or another MCU)?** Reads the file's metadata only — the actual
weights are never loaded, so it is fast and safe even on untrusted files.

Two ways to use it: a **CLI** (`ramcalc model.onnx --input-shape 1,3,96,96`) and
a **web app** that runs either fully in the browser (GitHub Pages) or against a
local backend for every format.

## Web app

<p align="center">
  <img src="assets/web-landing.png" alt="ramcalc landing page" width="640">
</p>

Drop a model file and get the breakdown instantly — the file never leaves your
machine. With the local backend running, all formats work, including activation
estimates:

<p align="center">
  <img src="assets/web-onnx-activation.png" alt="ramcalc ONNX result with activation estimate" width="640">
</p>

```bash
uv run ramcalc-web                       # http://127.0.0.1:8000
uv tool install "ramcalc[web]"           # then: ramcalc-web --port 8000
```

The same `docs/` frontend also deploys statically to **GitHub Pages** (no
backend): there it parses `.safetensors` entirely in the browser; other formats
show a hint to use the local server or CLI. No build step — plain HTML + ES
modules. Deploy via repository **Settings → Pages → Deploy from a branch →
`main` / `/docs`**.

## Will it fit on an MCU?

<p align="center">
  <img src="assets/web-device-fit.png" alt="ramcalc on-device fit verdict" width="640">
</p>

On a microcontroller, memory is split in two and `ramcalc` checks both:

- **Flash** holds the **weights** (read-only, in place). → checked against the
  device's flash budget.
- **SRAM** holds the **activation arena** — the *peak of simultaneously-live
  activation tensors*, computed by liveness analysis over the graph (the same
  thing a TFLite-Micro memory planner sizes). Weights do **not** sit in SRAM.

For each device it reports the **highest precision that fits**, so you see at a
glance whether you need to quantize:

```
$ ramcalc tinycnn.onnx --input-shape 1,1,32,32 -d esp32 -d nrf52840

       On-device fit  (weights → flash, activation peak → RAM)
│ Device    │     RAM │   Flash │ Verdict │ Note       │
│ ESP32     │  320 KB │ 4.00 MB │ ✓ fp32  │ fits as-is │
│ nRF52840  │  256 KB │ 1.00 MB │ ✓ fp32  │ fits as-is │

$ ramcalc resnet18.onnx --input-shape 1,3,224,224 -d esp32 -d esp32-s3-psram

│ ESP32            │           320 KB │ 4.00 MB │ ✗      │ too big even at int4 (RAM) │
│ ESP32-S3 + PSRAM │ 512 KB +8M PSRAM │ 8.00 MB │ ✓ int4 │ needs int4 quantization    │
```

The RAM verdict needs the forward graph, so use **ONNX** (or TorchScript) — a
plain `state_dict` only answers the flash side. The arena estimate is the
theoretical peak; a real TFLite-Micro arena adds per-op scratch and alignment,
so `ramcalc` leaves ~30 % SRAM headroom (`ARENA_SRAM_FRACTION`).

Known devices: `esp32`, `esp32-psram`, `esp32-s2`, `esp32-s3`, `esp32-s3-psram`,
`esp32-c3`, `rp2040`, `stm32f411`, `stm32f746`, `stm32h743`, `nrf52840`,
`nrf5340`. Without `-d`, a default shortlist is shown.

## CLI

```bash
uvx ramcalc model.safetensors                 # run without installing
uv run ramcalc model.onnx --input-shape 1,3,224,224
uv tool install ramcalc                        # permanent install
```

The breakdown is grouped so each number sits under the question it answers —
**weights** (storage/flash), **inference RAM** (weights + activation arena), and
**training RAM** are kept distinct:

```
resnet50.onnx  format=onnx  params=25,557,032  dtype=float32
                    Memory breakdown
│ Weights — storage / flash                │           │
│   Parameters (stored)                    │  97.29 MB │
├──────────────────────────────────────────┼───────────┤
│ Inference — RAM at runtime               │           │
│   Activation peak (arena)                │   9.19 MB │
│   Inference total                        │ 106.48 MB │
├──────────────────────────────────────────┼───────────┤
│ Training — RAM                           │           │
│   Activations (forward sum, 1,3,224,224) │ 198.18 MB │
│   Gradients                              │  97.29 MB │
│   Optimizer                              │ 194.58 MB │
│   Training total                         │ 587.34 MB │
└──────────────────────────────────────────┴───────────┘
      Weights memory by precision  (fp32 = uncompressed baseline)
│ fp32         │     4 │ 97.29 MB │   0.0% │ baseline · full precision │
│ fp16 / bf16  │     2 │ 48.64 MB │  50.0% │ half precision            │
│ int8         │     1 │ 24.32 MB │  75.0% │ 8-bit weights             │
│ int4         │   0.5 │ 12.16 MB │  87.5% │ nominal 4-bit             │
```

| Option | Meaning |
|---|---|
| `--input-shape`, `-s` | Input shape for the activation estimate, e.g. `1,3,224,224` |
| `--device`, `-d` | Target device(s) to check fit for (repeatable), e.g. `-d esp32 -d rp2040` |
| `--optimizer`, `-o` | `adam` (default), `adamw`, `sgd`, `sgd_momentum`, `rmsprop`, `none` |
| `--mixed-precision`, `--amp` | Use the 16-bytes/param mixed-precision training estimate |
| `--verbose`, `-v` | Debug logging |

## Format support

| Format | Parameter RAM | Activation / arena | On-device RAM verdict | Needs extra |
|---|---|---|---|---|
| `.safetensors` | exact | — (no graph) | flash only | none |
| `.pt` / `.pth` (state_dict) | exact | — (no graph) | flash only | none |
| `.pt` (TorchScript) | exact | sum (profiler) | flash only | `torch` |
| `.onnx` | exact | sum + **peak arena** | **flash + RAM** | none |
| `.gguf` | exact (real block-quant bytes) | — (no graph) | flash only | none |

A plain `state_dict` (the common `.pt`/`.safetensors` case) only stores weights,
not the forward graph — so parameter (flash) RAM is exact, but the activation
arena needed for the on-device RAM verdict cannot be derived without the graph.
Export to **ONNX** for the full "fits on device?" answer.

## How memory is computed

- **Parameters**: `Σ tensor_elements × bytes_per_dtype` from the file metadata.
  This counts every tensor in the file, which is what actually occupies RAM —
  so it can exceed the "parameter count" quoted for an architecture, because a
  state_dict also stores non-learnable **buffers** (BatchNorm `running_mean`/
  `running_var`/`num_batches_tracked`). When such buffers are detected by name,
  the output splits learnable vs buffers. The split is name-based and only
  recognises the unambiguous running statistics; other buffers count as
  parameters.
- **Training**: gradients (`1×` params) + optimizer states (Adam `2×`, fp32) +
  fp32 master copy under mixed precision (the standard 16-bytes/param rule).
- **Activations (forward sum)**: the **sum of all forward intermediate
  tensors**, from ONNX shape inference or a TorchScript memory-profiler run. A
  conservative upper bound close to the *training* footprint (activations kept
  for backward), **not** the inference peak.
- **Activation peak (arena)**: the **maximum of simultaneously-live activation
  tensors**, from liveness analysis over the ONNX graph — birth at production,
  death at last use, weights excluded. This is the inference RAM that matters on
  device (what a TFLite-Micro `GreedyMemoryPlanner` sizes). Only available with
  a graph (ONNX).
- **Quantization**: realistic bytes per weight including block-scale overhead
  (NF4 ≈ 0.52, GGUF Q4_K_M ≈ 0.57), not just the nominal 4-bit 0.5.

## Logging

Logging uses the stdlib `logging` module (warnings by default); pass `--verbose`
for debug output.

## Development

```bash
uv sync --extra web          # core + web backend + test deps
uv run pytest                # 48 tests; torch paths auto-skip without the extra
```

The browser memory/quantization logic in `docs/js/memory.js` mirrors
`src/ramcalc/memory.py`; keep the two in sync.
