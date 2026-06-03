from __future__ import annotations

from pathlib import Path
from typing import List, Optional

import typer
from rich.console import Console
from rich.table import Table

from .devices import DEVICES
from .loaders import load_model
from .log import setup_logging
from .report import Report, build_report

app = typer.Typer(add_completion=False, help="Estimate model RAM usage and quantization savings.")
console = Console()


def _format_bytes(num: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(num) < 1024.0:
            return f"{num:.2f} {unit}"
        num /= 1024.0
    return f"{num:.2f} PB"


def _parse_shape(raw: Optional[str]) -> Optional[tuple[int, ...]]:
    if not raw:
        return None
    try:
        return tuple(int(x) for x in raw.replace("x", ",").split(",") if x.strip())
    except ValueError as exc:
        raise typer.BadParameter(f"Invalid --input-shape '{raw}', expected e.g. 1,3,224,224") from exc


def _render(report: Report) -> None:
    model = report.model
    header = (
        f"[bold]{Path(model.path).name}[/bold]  "
        f"format=[cyan]{model.format}[/cyan]  "
        f"params=[green]{model.num_params:,}[/green]"
    )
    if model.buffer_params:
        header += (
            f" ([green]{model.learnable_params:,}[/green] learnable "
            f"+ [magenta]{model.buffer_params:,}[/magenta] buffers)"
        )
    header += f"  dtype=[yellow]{model.dominant_dtype}[/yellow]"
    console.print(header)

    t = report.training
    shape = ",".join(map(str, report.input_shape)) if report.input_shape else "batch=1"
    summary = Table(title="Memory breakdown", show_header=True, header_style="bold")
    summary.add_column("Component")
    summary.add_column("Size", justify="right")

    summary.add_row("[bold cyan]Weights — storage / flash[/bold cyan]", "")
    summary.add_row("  Parameters (stored)", _format_bytes(report.param_bytes))
    if model.buffer_params:
        summary.add_row("    ├─ learnable", _format_bytes(report.param_bytes - model.buffer_bytes))
        summary.add_row("    └─ buffers (running stats)", _format_bytes(model.buffer_bytes))

    summary.add_section()
    summary.add_row("[bold cyan]Inference — RAM at runtime[/bold cyan]", "")
    if report.activation_peak_bytes is not None:
        summary.add_row("  Activation peak (arena)", _format_bytes(report.activation_peak_bytes))
    elif report.activation_bytes is not None:
        summary.add_row("  Activation peak", "[dim]no arena — needs ONNX graph[/dim]")
    else:
        summary.add_row("  Activations", "[dim]n/a (weights-only file)[/dim]")
    summary.add_row("  [bold]Inference total[/bold]", _format_bytes(report.inference_bytes))

    summary.add_section()
    summary.add_row("[bold cyan]Training — RAM[/bold cyan]", "")
    if report.activation_bytes is not None:
        summary.add_row(f"  Activations (forward sum, {shape})", _format_bytes(report.activation_bytes))
    summary.add_row("  Gradients", _format_bytes(t.gradients))
    summary.add_row("  Optimizer", _format_bytes(t.optimizer))
    if t.master_copy:
        summary.add_row("  fp32 master copy", _format_bytes(t.master_copy))
    summary.add_row("  [bold]Training total[/bold]", _format_bytes(report.training_bytes))
    console.print(summary)

    quant = Table(
        title="Weights memory by precision  (fp32 = uncompressed baseline)",
        show_header=True,
        header_style="bold",
    )
    quant.add_column("Scheme")
    quant.add_column("Bytes/param", justify="right")
    quant.add_column("Total", justify="right")
    quant.add_column("Saving vs fp32", justify="right")
    quant.add_column("Note", style="dim")
    for row in report.quant_rows:
        quant.add_row(
            row.name,
            f"{row.bytes_per_param:g}",
            _format_bytes(row.total_bytes),
            f"{row.saving_vs_fp32 * 100:.1f}%",
            row.note,
        )
    console.print(quant)
    console.print(
        "[dim]Weights only — activations and training memory are separate (see summary above).[/dim]"
    )

    _render_devices(report)


def _device_verdict(verdict) -> tuple[str, str]:
    """(verdict cell, note) for one device."""
    if not verdict.ram_known:
        # No graph: judge weights against flash only.
        weights = next((s for s in verdict.schemes if s.flash_ok), None)
        if weights is None:
            return "[red]✗ flash[/red]", "weights too big for flash"
        tag = "fit" if weights.name == "fp32" else f"need {weights.name}"
        return f"[yellow]weights {tag}[/yellow]", "RAM unknown — use ONNX for arena"

    best = verdict.best_fit
    if best is None:
        binding = verdict.schemes[-1]  # int4, the smallest
        reason = "RAM" if not binding.ram_ok else "flash"
        return "[red]✗[/red]", f"too big even at int4 ({reason})"
    if best.name == "fp32":
        return "[green]✓ fp32[/green]", "fits as-is"
    color = "green" if best.name == "fp16" else "yellow"
    return f"[{color}]✓ {best.name}[/{color}]", f"needs {best.name} quantization"


def _render_devices(report: Report) -> None:
    table = Table(
        title="On-device fit  (weights → flash, activation peak → RAM)",
        show_header=True,
        header_style="bold",
    )
    table.add_column("Device")
    table.add_column("RAM", justify="right")
    table.add_column("Flash", justify="right")
    table.add_column("Verdict")
    table.add_column("Note", style="dim")
    for v in report.devices:
        ram = f"{v.device.sram_kb} KB"
        if v.device.psram_kb:
            ram += f" +{v.device.psram_kb // 1024}M PSRAM"
        verdict, note = _device_verdict(v)
        table.add_row(v.device.name, ram, _format_bytes(v.device.flash_bytes), verdict, note)
    console.print(table)
    if not report.devices[0].ram_known:
        console.print(
            "[dim]RAM verdict needs the forward graph — export to ONNX for the arena estimate.[/dim]"
        )


@app.command()
def main(
    model_path: Path = typer.Argument(..., exists=True, dir_okay=False, help="Path to model file"),
    input_shape: Optional[str] = typer.Option(
        None, "--input-shape", "-s", help="Input shape for activation estimate, e.g. 1,3,224,224"
    ),
    optimizer: str = typer.Option("adam", "--optimizer", "-o", help="adam|adamw|sgd|sgd_momentum|rmsprop|none"),
    mixed_precision: bool = typer.Option(False, "--mixed-precision", "--amp", help="Mixed-precision training memory"),
    device: Optional[List[str]] = typer.Option(
        None, "--device", "-d", help=f"Target device(s) to check; known: {', '.join(DEVICES)}"
    ),
    verbose: bool = typer.Option(False, "--verbose", "-v", help="Debug logging"),
) -> None:
    setup_logging(verbose)
    if device:
        unknown = [d for d in device if d.lower() not in DEVICES]
        if unknown:
            raise typer.BadParameter(f"unknown device(s): {', '.join(unknown)}")
    try:
        model = load_model(model_path)
    except (ValueError, ImportError, KeyError) as exc:
        console.print(f"[red]Error:[/red] {exc}")
        raise typer.Exit(1) from exc
    report = build_report(
        model,
        optimizer=optimizer,
        mixed_precision=mixed_precision,
        input_shape=_parse_shape(input_shape),
        targets=device or None,
    )
    _render(report)


if __name__ == "__main__":
    app()
