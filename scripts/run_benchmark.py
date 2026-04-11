from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import run_benchmark


app = typer.Typer(help="Run the sequential ClaimBench GLM-OCR benchmark.")
console = Console()


@app.command()
def main(
    dataset_path: Path | None = typer.Option(None, help="Dataset JSONL path."),
    run_dir: Path | None = typer.Option(None, help="Output run directory."),
    limit: int | None = typer.Option(None, help="Optional maximum number of samples."),
) -> None:
    settings = Settings()
    output_dir = run_benchmark(
        settings,
        dataset_path=dataset_path,
        run_dir=run_dir,
        limit=limit,
    )
    console.print(f"Wrote benchmark artifacts to {output_dir}")


if __name__ == "__main__":
    app()
