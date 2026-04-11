from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.config.settings import Settings
from claimbench.use_cases.build_dataset import build_dataset


app = typer.Typer(help="Build the normalized ClaimBench JSONL dataset.")
console = Console()


@app.command()
def main(
    overwrite_rendered: bool = typer.Option(
        False,
        "--overwrite-rendered",
        help="Re-render PDF pages even when PNG files already exist.",
    ),
    output_path: Path | None = typer.Option(None, help="Override dataset JSONL output path."),
) -> None:
    settings = Settings()
    result = build_dataset(
        settings,
        overwrite_rendered=overwrite_rendered,
        output_path=output_path,
    )
    console.print(
        f"Wrote {result.row_count} dataset rows and {result.rendered_image_count} images "
        f"to {result.output_path}"
    )


if __name__ == "__main__":
    app()
