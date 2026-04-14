from __future__ import annotations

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
) -> None:
    settings = Settings()
    result = build_dataset(
        settings,
        overwrite_rendered=overwrite_rendered,
    )
    for item in result:
        console.print(
            f"Wrote {item.row_count} dataset rows and {item.rendered_image_count} images "
            f"to {item.output_path}"
        )


if __name__ == "__main__":
    app()
