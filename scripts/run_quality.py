from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.config.settings import Settings
from claimbench.use_cases.run_quality import evaluate_prediction_file


app = typer.Typer(help="Recompute quality metrics from an existing prediction JSONL.")
console = Console()


@app.command()
def main(
    predictions_path: Path = typer.Argument(..., help="Path to predictions.jsonl."),
    output_dir: Path = typer.Argument(..., help="Directory for metric outputs."),
    dataset_path: Path | None = typer.Option(None, help="Dataset JSONL path."),
) -> None:
    settings = Settings()
    result_dir = evaluate_prediction_file(
        dataset_path=dataset_path or settings.processed_dataset_path,
        predictions_path=predictions_path,
        output_dir=output_dir,
    )
    console.print(f"Wrote quality artifacts to {result_dir}")


if __name__ == "__main__":
    app()
