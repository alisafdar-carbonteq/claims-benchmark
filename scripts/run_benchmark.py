from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.config.samples import DEFAULT_SAMPLE_NAME, SAMPLE_NAMES, resolve_benchmark_dataset_path
from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import run_benchmark


app = typer.Typer(help="Run the sequential ClaimBench GLM-OCR benchmark.")
console = Console()


@app.command()
def main(
    dataset_path: Path | None = typer.Option(None, help="Dataset JSONL path."),
    sample: str | None = typer.Option(
        None,
        help=(
            f"Named processed sample to run ({', '.join(SAMPLE_NAMES)}). "
            f"Defaults to {DEFAULT_SAMPLE_NAME}."
        ),
    ),
    run_dir: Path | None = typer.Option(None, help="Output run directory."),
    limit: int | None = typer.Option(None, help="Optional maximum number of samples."),
) -> None:
    settings = Settings()
    try:
        resolved_dataset_path = resolve_benchmark_dataset_path(settings.data_root, dataset_path, sample)
    except ValueError as exc:
        raise typer.BadParameter(str(exc)) from exc
    output_dir = run_benchmark(
        settings,
        dataset_path=resolved_dataset_path,
        run_dir=run_dir,
        limit=limit,
    )
    console.print(f"Wrote benchmark artifacts to {output_dir}")


if __name__ == "__main__":
    app()
