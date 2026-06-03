import pytest
from typer.testing import CliRunner

from ramcalc.cli import _format_bytes, _parse_shape, app

runner = CliRunner()


def test_parse_shape_variants():
    assert _parse_shape("1,3,224,224") == (1, 3, 224, 224)
    assert _parse_shape("1x3x224x224") == (1, 3, 224, 224)
    assert _parse_shape(None) is None


def test_parse_shape_invalid():
    import typer

    with pytest.raises(typer.BadParameter):
        _parse_shape("1,foo,3")


def test_format_bytes_scales_units():
    assert _format_bytes(512) == "512.00 B"
    assert _format_bytes(1536) == "1.50 KB"
    assert _format_bytes(2 * 1024**3) == "2.00 GB"


def test_cli_runs_on_safetensors(safetensors_file):
    result = runner.invoke(app, [str(safetensors_file)])
    assert result.exit_code == 0
    assert "Weights memory by precision" in result.stdout
    assert "params" in result.stdout


def test_cli_onnx_with_input_shape(onnx_file):
    result = runner.invoke(app, [str(onnx_file), "--input-shape", "1,8"])
    assert result.exit_code == 0
    assert "Activations" in result.stdout


def test_cli_unknown_format_exits_nonzero(tmp_path):
    p = tmp_path / "mystery.dat"
    p.write_bytes(b"not a model")
    result = runner.invoke(app, [str(p)])
    assert result.exit_code == 1
    assert "Error" in result.stdout
