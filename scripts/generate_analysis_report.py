from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.config.run_suites import resolve_runs_suite_dir
from claimbench.config.samples import DEFAULT_SAMPLE_NAME
from claimbench.config.settings import Settings
from claimbench.use_cases.generate_analysis_report import generate_analysis_report


app = typer.Typer(help="Generate a marimo ClaimBench analysis report for run suites.")
console = Console()


@app.command()
def main(
    runs_suite: list[str] | None = typer.Option(
        None,
        "--runs-suite",
        help="Run-suite directory under data/runs. Can be provided multiple times.",
    ),
    output_dir: Path | None = typer.Option(
        None,
        help="Report output directory. Required when more than one --runs-suite is supplied.",
    ),
    title: str | None = typer.Option(None, help="Report title."),
    sample: str | None = typer.Option(None, help="Processed sample name for report context."),
    dataset_path: Path | None = typer.Option(None, help="Dataset JSONL path for report context."),
    overwrite: bool = typer.Option(False, help="Replace an existing generated report."),
) -> None:
    settings = Settings()
    suite_values = runs_suite or [settings.runs_suite or DEFAULT_SAMPLE_NAME]
    resolved_suites = [
        resolve_runs_suite_dir(settings.data_root, value, default_suite=DEFAULT_SAMPLE_NAME)
        for value in suite_values
    ]
    output = generate_analysis_report(
        runs_suites=resolved_suites,
        data_root=settings.data_root,
        output_dir=output_dir,
        title=title,
        sample=sample,
        dataset_path=dataset_path,
        overwrite=overwrite,
    )
    console.print(f"Wrote analysis report to {output}")


if __name__ == "__main__":
    app()
