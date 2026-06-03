from conftest import requires_torch

from ramcalc.activations import estimate_activations
from ramcalc.loaders import load_model
from ramcalc.report import build_report


@requires_torch
def test_torchscript_params_extracted(torchscript_file):
    m = load_model(torchscript_file)
    assert m.format == "pytorch"
    assert m.metadata["torchscript"] is True
    assert m.num_params == 4 * 8 + 8 + 8 * 2 + 2  # fc + head weights/biases


@requires_torch
def test_torchscript_activation_estimate(torchscript_file):
    m = load_model(torchscript_file)
    activation = estimate_activations(m, (1, 4))
    assert activation is not None and activation > 0


@requires_torch
def test_torchscript_report_includes_activation(torchscript_file):
    report = build_report(load_model(torchscript_file), input_shape=(1, 4))
    assert report.activation_bytes is not None
    assert report.inference_bytes > report.param_bytes
