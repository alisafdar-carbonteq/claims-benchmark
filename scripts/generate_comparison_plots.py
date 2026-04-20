from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console
import pandas as pd

from claimbench.config.run_suites import comparison_plots_dir_for_suite, resolve_runs_suite_dir
from claimbench.config.samples import DEFAULT_SAMPLE_NAME
from claimbench.config.settings import Settings
from claimbench.use_cases.generate_comparison_plots import (
    comparison_warnings,
    generate_comparison_plots,
)


app = typer.Typer(help="Generate cross-run model comparison plots.")
console = Console()


@app.command()
def main(
    runs_suite: str | None = typer.Option(
        None,
        help="Run-suite directory under data/runs. Defaults to CLAIMBENCH_RUNS_SUITE or sample-b.",
    ),
    runs_dir: Path | None = typer.Option(None, help="Directory containing run folders."),
    output_dir: Path | None = typer.Option(
        None,
        help="Directory where comparison plots and CSV will be written.",
    ),
    overwrite: bool = typer.Option(False, help="Replace existing comparison outputs."),
) -> None:
    if runs_suite is not None and runs_dir is not None:
        raise typer.BadParameter("--runs-suite cannot be used together with --runs-dir")
    settings = Settings()
    if runs_dir is None:
        suite_dir = resolve_runs_suite_dir(
            settings.data_root,
            runs_suite or settings.runs_suite,
            default_suite=DEFAULT_SAMPLE_NAME,
        )
        resolved_runs_dir = suite_dir
        resolved_output_dir = output_dir or comparison_plots_dir_for_suite(suite_dir)
    else:
        resolved_runs_dir = runs_dir
        resolved_output_dir = output_dir or (runs_dir / "comparison_plots")

    outputs = generate_comparison_plots(
        runs_dir=resolved_runs_dir,
        output_dir=resolved_output_dir,
        overwrite=overwrite,
    )
    summary_path = resolved_output_dir / "comparison_summary.csv"
    if summary_path.exists():
        for warning in comparison_warnings(pd.read_csv(summary_path)):
            console.print(f"[yellow]Warning:[/yellow] {warning}")
    console.print(f"Wrote {len(outputs)} comparison artifacts to {resolved_output_dir}")


if __name__ == "__main__":
    app()
