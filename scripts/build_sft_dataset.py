from __future__ import annotations

from pathlib import Path

import typer
from rich.console import Console

from claimbench.sft.fch_cms1500 import (
    DEFAULT_RENDER_DPI,
    DEFAULT_SPLIT_SEED,
    DEFAULT_VALIDATION_RATIO,
    FCH_CMS1500_CSV,
    FCH_CMS1500_SFT_ROOT,
    build_fch_cms1500_sft_dataset,
    push_sft_datasets_to_hub,
)


app = typer.Typer(help="Build SFT datasets for CMS-1500 VLM fine-tuning.")
console = Console()


@app.command()
def main(
    csv_path: Path = typer.Option(FCH_CMS1500_CSV, help="FCH CMS-1500 CSV path."),
    output_root: Path = typer.Option(FCH_CMS1500_SFT_ROOT, help="SFT output root."),
    render_dpi: int = typer.Option(DEFAULT_RENDER_DPI, help="PDF render DPI for SFT images."),
    overwrite_rendered: bool = typer.Option(
        False,
        "--overwrite-rendered",
        help="Re-render PNG pages even when output files already exist.",
    ),
    validation_ratio: float = typer.Option(
        DEFAULT_VALIDATION_RATIO,
        min=0.01,
        max=0.99,
        help="Held-out validation fraction.",
    ),
    seed: int = typer.Option(DEFAULT_SPLIT_SEED, help="Deterministic split seed."),
    skip_build: bool = typer.Option(
        False,
        "--skip-build",
        help="Reuse existing SFT JSONL/image outputs and only run the requested upload step.",
    ),
    push_to_hub: bool = typer.Option(False, help="Push generated datasets to Hugging Face Hub."),
    gemma_repo_id: str | None = typer.Option(None, help="Hub dataset repo for Gemma rows."),
    qianfan_repo_id: str | None = typer.Option(None, help="Hub dataset repo for Qianfan rows."),
    public: bool = typer.Option(False, help="Create public Hub datasets instead of private ones."),
    max_shard_size: str = typer.Option(
        "100MB",
        help="Maximum Parquet shard size for Hugging Face uploads.",
    ),
) -> None:
    if skip_build:
        if not push_to_hub:
            raise typer.BadParameter("--skip-build is only useful with --push-to-hub")
        console.print(f"Skipped build; using existing SFT outputs under {output_root}")
    else:
        result = build_fch_cms1500_sft_dataset(
            csv_path=csv_path,
            output_root=output_root,
            render_dpi=render_dpi,
            overwrite_rendered=overwrite_rendered,
            validation_ratio=validation_ratio,
            seed=seed,
        )

        console.print(
            f"Wrote {result.total_rows} rows "
            f"({result.train_rows} train / {result.validation_rows} validation) "
            f"and {result.rendered_image_count} rendered page image(s) under {result.output_root}"
        )
        for label, path in sorted(result.files.items()):
            console.print(f"{label}: {path}")

    if push_to_hub:
        pushed = push_sft_datasets_to_hub(
            output_root=output_root,
            gemma_repo_id=gemma_repo_id,
            qianfan_repo_id=qianfan_repo_id,
            private=not public,
            max_shard_size=max_shard_size,
        )
        if not pushed:
            raise typer.BadParameter(
                "--push-to-hub requires --gemma-repo-id and/or --qianfan-repo-id"
            )
        for name, repo_id in sorted(pushed.items()):
            console.print(f"Pushed {name} dataset to {repo_id}")


if __name__ == "__main__":
    app()
