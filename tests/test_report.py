from ramcalc.loaders import load_model
from ramcalc.report import build_report, report_to_dict


def test_report_state_dict_has_no_activation(pt_file):
    report = build_report(load_model(pt_file), optimizer="adam")
    assert report.activation_bytes is None
    assert report.inference_bytes == report.param_bytes
    assert report.training_bytes == report.training.total


def test_report_onnx_includes_activation(onnx_file):
    report = build_report(load_model(onnx_file), input_shape=(1, 8))
    assert report.activation_bytes is not None
    assert report.inference_bytes > report.param_bytes


def test_report_quant_rows_present(safetensors_file):
    report = build_report(load_model(safetensors_file))
    names = {r.name for r in report.quant_rows}
    assert {"fp32", "int8", "int4"} <= names


def test_report_to_dict_mirrors_frontend_shape(safetensors_file):
    data = report_to_dict(build_report(load_model(safetensors_file)))
    assert set(data) == {"model", "report"}
    assert set(data["model"]) >= {
        "numParams", "learnableParams", "bufferParams", "paramBytes", "bufferBytes", "dominantDtype",
    }
    assert set(data["report"]) >= {"quantRows", "training", "trainingTotal", "activationBytes", "devices"}
    row = data["report"]["quantRows"][0]
    assert set(row) == {"name", "bytesPerParam", "totalBytes", "savingVsFp32", "note"}


def test_report_onnx_has_activation_peak_and_device_verdicts(onnx_file):
    report = build_report(load_model(onnx_file), input_shape=(1, 8))
    assert report.activation_peak_bytes is not None
    assert report.devices and report.devices[0].ram_known


def test_report_state_dict_devices_ram_unknown(safetensors_file):
    report = build_report(load_model(safetensors_file))
    assert report.activation_peak_bytes is None
    assert report.devices and not report.devices[0].ram_known
