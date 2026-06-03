from __future__ import annotations

from dataclasses import dataclass

from .devices import ARENA_SRAM_FRACTION, Device

# Precision ladder used for the "what would fit" verdict.
PRECISION_LADDER = [("fp32", 4.0), ("fp16", 2.0), ("int8", 1.0), ("int4", 0.5)]


@dataclass(frozen=True)
class SchemeFit:
    name: str
    weight_bytes: float
    arena_bytes: float | None  # None when no graph is available
    flash_ok: bool
    ram_ok: bool | None

    @property
    def fits(self) -> bool:
        return self.flash_ok and self.ram_ok is True


@dataclass
class DeviceVerdict:
    device: Device
    schemes: list[SchemeFit]

    @property
    def ram_known(self) -> bool:
        return self.schemes[0].arena_bytes is not None

    @property
    def best_fit(self) -> SchemeFit | None:
        """Highest precision that fits both flash and RAM, or None. Memory is
        monotonic in precision, so this is the best quality the device can run."""
        return next((s for s in self.schemes if s.fits), None)


def evaluate_device(device: Device, num_params: int, activation_peak: float | None) -> DeviceVerdict:
    ram_budget = device.ram_bytes * ARENA_SRAM_FRACTION
    schemes = []
    for name, bpp in PRECISION_LADDER:
        weight_bytes = num_params * bpp
        flash_ok = weight_bytes <= device.flash_bytes
        if activation_peak is None:
            arena, ram_ok = None, None
        else:
            arena = activation_peak * (bpp / 4.0)
            ram_ok = arena <= ram_budget
        schemes.append(SchemeFit(name, weight_bytes, arena, flash_ok, ram_ok))
    return DeviceVerdict(device, schemes)


def evaluate_devices(
    devices: list[Device], num_params: int, activation_peak: float | None
) -> list[DeviceVerdict]:
    return [evaluate_device(d, num_params, activation_peak) for d in devices]
