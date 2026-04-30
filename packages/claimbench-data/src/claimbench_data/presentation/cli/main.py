from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench_core.infrastructure.services.settings import Settings
from claimbench_data.infrastructure.services.data_application_factory import (
    build_sample_evaluation_datasets,
    default_data_application,
)
from claimbench_data.infrastructure.services.fch_cms1500_sft_dataset_builder import (
    DEFAULT_RENDER_DPI,
    DEFAULT_SPLIT_SEED,
    DEFAULT_VALIDATION_RATIO,
    FCH_CMS1500_CSV,
)


app = typer.Typer(help="ClaimBench raw data processing and dataset publishing.")
console = Console()


@app.command()
def build_eval(
    raw_root: Path | None = typer.Option(None, help="Raw dataset root."),
    output: Path | None = typer.Option(None, help="Directory that receives dataset.jsonl."),
    overwrite_rendered: bool = typer.Option(False, "--overwrite-rendered"),
) -> None:
    settings = Settings()
    application = default_data_application()
    if raw_root is None or output is None:
        results = build_sample_evaluation_datasets(
            application,
            settings,
            overwrite_rendered=overwrite_rendered,
        )
        for result in results:
            console.print(f"{result.output_path} ({result.row_count} rows)")
        return

    result = application.build_evaluation_dataset(
        raw_root=raw_root,
        output=output,
        render_dpi=settings.render_dpi,
        overwrite_rendered=overwrite_rendered,
    )
    console.print(f"Wrote {result.row_count} rows to {result.output_path}")
    if result.manifest_path:
        console.print(f"Manifest: {result.manifest_path}")


@app.command()
def build_sft(
    raw_root: Path = typer.Option(FCH_CMS1500_CSV.parent, help="FCH CMS-1500 raw directory."),
    output: Path = typer.Option(Path("data/sft/fch-generic"), help="Generic SFT output root."),
    validation_ratio: float = typer.Option(DEFAULT_VALIDATION_RATIO, min=0.01, max=0.99),
    seed: int = typer.Option(DEFAULT_SPLIT_SEED),
    render_dpi: int = typer.Option(DEFAULT_RENDER_DPI),
    overwrite_rendered: bool = typer.Option(False, "--overwrite-rendered"),
) -> None:
    result = default_data_application().build_sft_dataset(
        raw_root=raw_root,
        output=output,
        render_dpi=render_dpi,
        overwrite_rendered=overwrite_rendered,
        validation_ratio=validation_ratio,
        seed=seed,
    )
    console.print(
        f"Wrote {result.total_rows} generic SFT rows "
        f"({result.train_rows} train / {result.validation_rows} validation) under {result.output_root}"
    )
    console.print(f"Manifest: {result.manifest_path}")


@app.command()
def publish(
    manifest: Path = typer.Option(..., help="Dataset manifest path."),
    to: str = typer.Option(..., help="Destination URI, e.g. hf://org/dataset."),
    public: bool = typer.Option(False, help="Publish publicly instead of privately."),
    max_shard_size: str = typer.Option("100MB"),
) -> None:
    if not to.startswith("hf://"):
        raise typer.BadParameter("Only hf:// dataset publishing is implemented.")
    pushed = default_data_application().publish_dataset(
        manifest=manifest,
        destination_uri=to,
        private=not public,
        max_shard_size=max_shard_size,
    )
    console.print(f"Pushed dataset to {pushed['generic']}")


def main() -> None:
    app()


if __name__ == "__main__":
    main()
