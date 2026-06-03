import tempfile
from pathlib import Path
from typing import Optional

from .loaders import load_model
from .log import setup_logging
from .report import build_report, report_to_dict


def _static_dir() -> Path:
    pkg = Path(__file__).parent
    for candidate in (pkg / "_webstatic", pkg.parent.parent / "docs"):
        if (candidate / "index.html").is_file():
            return candidate
    raise RuntimeError("web frontend (docs/) not found")


def create_app():
    from fastapi import FastAPI, File, Form, HTTPException, UploadFile
    from fastapi.staticfiles import StaticFiles

    app = FastAPI(title="ramcalc")

    @app.get("/api/health")
    def health() -> dict:
        return {"status": "ok", "formats": [".safetensors", ".pt", ".pth", ".onnx", ".gguf"]}

    @app.post("/api/analyze")
    async def analyze(
        file: UploadFile = File(...),
        optimizer: str = Form("adam"),
        mixed_precision: bool = Form(False),
        input_shape: Optional[str] = Form(None),
    ) -> dict:
        shape = None
        if input_shape:
            shape = tuple(int(x) for x in input_shape.replace("x", ",").split(",") if x.strip())
        suffix = Path(file.filename or "model").suffix
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=True) as tmp:
            tmp.write(await file.read())
            tmp.flush()
            try:
                model = load_model(tmp.name)
            except (ValueError, ImportError, KeyError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            model.path = file.filename or model.path
            report = build_report(model, optimizer, mixed_precision, shape)
            return report_to_dict(report)

    app.mount("/", StaticFiles(directory=_static_dir(), html=True), name="static")
    return app


def run(host: str = "127.0.0.1", port: int = 8000) -> None:
    try:
        import uvicorn
    except ImportError as exc:
        raise SystemExit("Web UI needs the 'web' extra: uv tool install 'ramcalc[web]'") from exc

    setup_logging()
    print(f"ramcalc web UI on http://{host}:{port}")
    uvicorn.run(create_app(), host=host, port=port)


def cli() -> None:
    import typer

    typer.run(run)


if __name__ == "__main__":
    cli()
