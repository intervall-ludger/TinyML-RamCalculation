from __future__ import annotations

from .log import get_logger
from .types import LoadedModel

logger = get_logger(__name__)


def _torchscript_provider(path: str):
    try:
        import torch
        from torch.profiler import ProfilerActivity, profile
    except ImportError:
        return None

    def provider(input_shape: tuple[int, ...]) -> float:
        # ScriptModules reject forward hooks, so measure the forward-pass
        # allocation footprint with the memory profiler instead.
        module = torch.jit.load(path, map_location="cpu").eval()
        with torch.no_grad():
            with profile(
                activities=[ProfilerActivity.CPU], profile_memory=True, acc_events=True
            ) as prof:
                module(torch.zeros(*input_shape))
        return float(sum(max(0, e.cpu_memory_usage) for e in prof.key_averages()))

    return provider


def estimate_activation_peak(model: LoadedModel, input_shape: tuple[int, ...]) -> float | None:
    """Peak of simultaneously-live activations (on-device arena size). Only the
    graph-based loaders (onnx) provide this."""
    if model.activation_peak_provider is not None:
        return model.activation_peak_provider(input_shape)
    return None


def estimate_activations(model: LoadedModel, input_shape: tuple[int, ...]) -> float | None:
    """Forward-pass activation footprint in bytes, or None when the file has no
    parsable graph (plain state_dict / safetensors / gguf)."""
    if model.activation_provider is not None:
        return model.activation_provider(input_shape)
    if model.format == "pytorch" and model.metadata.get("torchscript"):
        provider = _torchscript_provider(model.path)
        if provider is not None:
            try:
                return provider(input_shape)
            except Exception as exc:
                logger.warning("torchscript activation estimate failed: %s", exc)
    return None
