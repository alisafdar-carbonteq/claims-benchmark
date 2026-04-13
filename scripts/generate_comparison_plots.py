from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
import pandas as pd

from claimbench.use_cases.generate_comparison_plots import (
    comparison_warnings,
    generate_comparison_plots,
)


app = typer.Typer(help="Generate cross-run model comparison plots.")
console = Console()


@app.command()
def main(
    runs_dir: Path = typer.Option(Path("data/runs"), help="Directory containing run folders."),
    output_dir: Path = typer.Option(
        Path("data/runs/comparison_plots"),
        help="Directory where comparison plots and CSV will be written.",
    ),
    overwrite: bool = typer.Option(False, help="Replace existing comparison outputs."),
) -> None:
    outputs = generate_comparison_plots(
        runs_dir=runs_dir,
        output_dir=output_dir,
        overwrite=overwrite,
    )
    summary_path = output_dir / "comparison_summary.csv"
    if summary_path.exists():
        for warning in comparison_warnings(pd.read_csv(summary_path)):
            console.print(f"[yellow]Warning:[/yellow] {warning}")
    console.print(f"Wrote {len(outputs)} comparison artifacts to {output_dir}")


if __name__ == "__main__":
    app()
