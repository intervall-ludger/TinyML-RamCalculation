from __future__ import annotations

from pathlib import Path

from ..types import LoadedModel
from . import gguf_loader, onnx_loader, pytorch_loader, safetensors_loader

_EXTENSIONS = {
    ".safetensors": safetensors_loader.load,
    ".pt": pytorch_loader.load,
    ".pth": pytorch_loader.load,
    ".bin": pytorch_loader.load,
    ".ckpt": pytorch_loader.load,
    ".onnx": onnx_loader.load,
    ".gguf": gguf_loader.load,
}


def detect_format(path: Path) -> str:
    suffix = path.suffix.lower()
    if suffix in _EXTENSIONS:
        return suffix
    with path.open("rb") as fh:
        magic = fh.read(8)
    if magic[:4] == b"GGUF":
        return ".gguf"
    if magic[:2] == b"PK":  # zip container -> modern torch .pt
        return ".pt"
    if magic[:2] == b"\x08\x00" or b"onnx" in magic.lower():
        return ".onnx"
    raise ValueError(f"Cannot detect model format for {path.name} (unknown extension and magic bytes)")


def load_model(path: str | Path) -> LoadedModel:
    p = Path(path)
    if not p.is_file():
        raise FileNotFoundError(p)
    return _EXTENSIONS[detect_format(p)](p)
