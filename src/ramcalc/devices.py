from __future__ import annotations

from dataclasses import dataclass

KB = 1024


@dataclass(frozen=True)
class Device:
    name: str
    sram_kb: int  # on-chip RAM usable for data (the activation arena lives here)
    flash_kb: int  # flash typically available for the model weights
    psram_kb: int = 0  # optional external PSRAM that can extend the arena
    note: str = ""

    @property
    def ram_bytes(self) -> int:
        return (self.sram_kb + self.psram_kb) * KB

    @property
    def flash_bytes(self) -> int:
        return self.flash_kb * KB


# Curated TinyML targets. SRAM values are the usable on-chip data RAM, not the
# raw die total (e.g. ESP32 lists 320 KB DRAM, not 520 KB). See README sources.
DEVICES: dict[str, Device] = {
    "esp32": Device("ESP32", 320, 4096, note="WROOM, 320 KB DRAM"),
    "esp32-psram": Device("ESP32 + PSRAM", 320, 4096, psram_kb=4096),
    "esp32-s2": Device("ESP32-S2", 320, 4096),
    "esp32-s3": Device("ESP32-S3", 512, 8192),
    "esp32-s3-psram": Device("ESP32-S3 + PSRAM", 512, 8192, psram_kb=8192),
    "esp32-c3": Device("ESP32-C3", 384, 4096),
    "rp2040": Device("RP2040", 264, 2048, note="Raspberry Pi Pico"),
    "stm32f411": Device("STM32F411", 128, 512),
    "stm32f746": Device("STM32F746", 320, 1024),
    "stm32h743": Device("STM32H743", 1024, 2048),
    "nrf52840": Device("nRF52840", 256, 1024, note="Arduino Nano 33 BLE"),
    "nrf5340": Device("nRF5340", 512, 1024),
}

# Default short list shown when no specific device is requested.
DEFAULT_TARGETS = ["esp32", "esp32-s3", "rp2040", "nrf52840", "stm32h743"]

# Fraction of SRAM realistically available for the tensor arena; the rest is
# stack, .bss and framework/interpreter overhead (TFLite Micro guidance).
ARENA_SRAM_FRACTION = 0.7


def get_device(name: str) -> Device:
    key = name.strip().lower()
    if key not in DEVICES:
        raise KeyError(f"unknown device '{name}'. Known: {', '.join(DEVICES)}")
    return DEVICES[key]
