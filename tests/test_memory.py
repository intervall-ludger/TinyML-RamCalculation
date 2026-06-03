import pytest

from ramcalc.memory import (
    dtype_bytes,
    normalize_dtype,
    quantization_table,
    training_memory,
)


def test_dtype_bytes_and_aliases():
    assert dtype_bytes("float32") == 4.0
    assert dtype_bytes("fp16") == 2.0
    assert dtype_bytes("bf16") == 2.0
    assert dtype_bytes("int8") == 1.0
    assert dtype_bytes("int4") == 0.5
    assert normalize_dtype("HALF") == "float16"


def test_quantization_savings():
    rows = {r.name: r for r in quantization_table(1_000_000)}
    assert rows["fp32"].saving_vs_fp32 == 0.0
    assert rows["fp16 / bf16"].saving_vs_fp32 == pytest.approx(0.5)
    assert rows["int8"].saving_vs_fp32 == pytest.approx(0.75)
    assert rows["int4"].saving_vs_fp32 == pytest.approx(0.875)
    # 4-bit real schemes sit just under nominal due to block scales.
    assert rows["nf4"].saving_vs_fp32 < 0.875


def test_training_memory_fp32_adam():
    t = training_memory(1000, optimizer="adam", mixed_precision=False)
    assert t.weights == 4000
    assert t.gradients == 4000
    assert t.optimizer == 8000  # Adam m+v in fp32
    assert t.master_copy == 0
    assert t.total == 16000


def test_training_memory_mixed_precision_16_bytes_rule():
    t = training_memory(1000, optimizer="adam", mixed_precision=True)
    # 2 (w) + 2 (grad) + 4 (master) + 8 (adam) = 16 bytes/param
    assert t.total == 16000


def test_training_memory_sgd_has_no_optimizer_state():
    t = training_memory(1000, optimizer="sgd")
    assert t.optimizer == 0


def test_training_memory_optimizer_variants():
    assert training_memory(1000, optimizer="sgd_momentum").optimizer == 4000
    assert training_memory(1000, optimizer="rmsprop").optimizer == 4000
    assert training_memory(1000, optimizer="adamw").optimizer == 8000


def test_quantization_table_zero_params_is_safe():
    rows = quantization_table(0)
    assert all(r.total_bytes == 0 and r.saving_vs_fp32 == 0.0 for r in rows)
