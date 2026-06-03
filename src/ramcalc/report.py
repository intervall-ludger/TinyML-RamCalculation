from __future__ import annotations

from dataclasses import dataclass

from .activations import estimate_activation_peak, estimate_activations
from .devices import DEFAULT_TARGETS, get_device
from .fits import DeviceVerdict, evaluate_devices
from .memory import QuantRow, TrainingMemory, quantization_table, training_memory
from .types import LoadedModel


@dataclass
class Report:
    model: LoadedModel
    quant_rows: list[QuantRow]
    training: TrainingMemory
    activation_bytes: float | None
    activation_peak_bytes: float | None
    input_shape: tuple[int, ...] | None
    devices: list[DeviceVerdict]

    @property
    def param_bytes(self) -> float:
        return self.model.param_bytes

    @property
    def inference_activation(self) -> float | None:
        """At inference, memory is reused, so the peak (arena) is the right
        number; fall back to the forward sum when no graph gives a peak."""
        if self.activation_peak_bytes is not None:
            return self.activation_peak_bytes
        return self.activation_bytes

    @property
    def inference_bytes(self) -> float:
        return self.param_bytes + (self.inference_activation or 0.0)

    @property
    def training_bytes(self) -> float:
        # Training keeps every forward activation for backward -> the sum.
        return self.training.total + (self.activation_bytes or 0.0)


def build_report(
    model: LoadedModel,
    optimizer: str = "adam",
    mixed_precision: bool = False,
    input_shape: tuple[int, ...] | None = None,
    targets: list[str] | None = None,
) -> Report:
    num_params = model.num_params
    shape = input_shape or (1,)
    activation = estimate_activations(model, shape)
    peak = estimate_activation_peak(model, shape)
    device_list = [get_device(t) for t in (targets or DEFAULT_TARGETS)]
    return Report(
        model=model,
        quant_rows=quantization_table(num_params),
        training=training_memory(num_params, optimizer, mixed_precision),
        activation_bytes=activation,
        activation_peak_bytes=peak,
        input_shape=input_shape,
        devices=evaluate_devices(device_list, num_params, peak),
    )


def report_to_dict(report: Report) -> dict:
    """Serialize to the same shape the browser's makeModel/buildReport produce,
    so app.js renders backend and client results identically."""
    m = report.model
    t = report.training
    return {
        "model": {
            "path": m.path,
            "format": m.format,
            "numParams": m.num_params,
            "learnableParams": m.learnable_params,
            "bufferParams": m.buffer_params,
            "paramBytes": m.param_bytes,
            "bufferBytes": m.buffer_bytes,
            "dominantDtype": m.dominant_dtype,
        },
        "report": {
            "quantRows": [
                {
                    "name": r.name,
                    "bytesPerParam": r.bytes_per_param,
                    "totalBytes": r.total_bytes,
                    "savingVsFp32": r.saving_vs_fp32,
                    "note": r.note,
                }
                for r in report.quant_rows
            ],
            "training": {
                "weights": t.weights,
                "gradients": t.gradients,
                "optimizer": t.optimizer,
                "masterCopy": t.master_copy,
            },
            "trainingTotal": t.total,
            "activationBytes": report.activation_bytes,
            "activationPeakBytes": report.activation_peak_bytes,
            "inputShape": list(report.input_shape) if report.input_shape else None,
            "devices": [
                {
                    "name": v.device.name,
                    "sramKb": v.device.sram_kb,
                    "psramKb": v.device.psram_kb,
                    "flashKb": v.device.flash_kb,
                    "ramKnown": v.ram_known,
                    "bestScheme": v.best_fit.name if v.best_fit else None,
                    "schemes": [
                        {
                            "name": s.name,
                            "weightBytes": s.weight_bytes,
                            "arenaBytes": s.arena_bytes,
                            "flashOk": s.flash_ok,
                            "ramOk": s.ram_ok,
                            "fits": s.fits,
                        }
                        for s in v.schemes
                    ],
                }
                for v in report.devices
            ],
        },
    }
