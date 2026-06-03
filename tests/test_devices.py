import pytest

from ramcalc.devices import ARENA_SRAM_FRACTION, get_device
from ramcalc.fits import evaluate_device


def test_get_device_known_and_unknown():
    assert get_device("esp32").sram_kb == 320
    assert get_device("ESP32").flash_kb == 4096  # case-insensitive
    with pytest.raises(KeyError):
        get_device("does-not-exist")


def test_tiny_model_fits_full_precision_everywhere():
    v = evaluate_device(get_device("esp32"), num_params=10_000, activation_peak=50 * 1024)
    assert v.ram_known
    assert v.best_fit is not None and v.best_fit.name == "fp32"


def test_large_model_fits_nothing_on_mcu():
    v = evaluate_device(get_device("nrf52840"), num_params=11_000_000, activation_peak=6 * 1024**2)
    assert v.best_fit is None


def test_best_fit_is_highest_precision_that_fits():
    # esp32 arena budget = 320 KB * 0.7 = 224 KB.
    # peak 300 KB: fp32 arena too big, fp16 (150 KB) fits -> highest fitting is fp16.
    v = evaluate_device(get_device("esp32"), num_params=10_000, activation_peak=300 * 1024)
    assert v.best_fit.name == "fp16"


def test_ram_unknown_without_graph():
    v = evaluate_device(get_device("esp32"), num_params=10_000, activation_peak=None)
    assert not v.ram_known
    assert v.best_fit is None  # fits requires a known RAM verdict
    assert v.schemes[0].flash_ok  # flash can still be judged


def test_arena_fraction_leaves_headroom():
    assert 0.0 < ARENA_SRAM_FRACTION < 1.0
