from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench_report.infrastructure.services.report_services import default_report_application


app = typer.Typer(help="ClaimBench report generation.")
console = Console()


@app.callback()
def callback() -> None:
    """Generate report artifacts from completed benchmark runs."""


@app.command()
def generate(
    runs: Path = typer.Option(..., help="Directory containing benchmark run directories."),
    output: Path = typer.Option(..., help="Report output directory."),
    overwrite: bool = typer.Option(False),
) -> None:
    outputs = default_report_application().generate(
        runs_dir=runs,
        output_dir=output,
        overwrite=overwrite,
    )
    console.print(f"Wrote {len(outputs)} report artifact(s) to {output}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
