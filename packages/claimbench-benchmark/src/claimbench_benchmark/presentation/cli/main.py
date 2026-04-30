from __future__ import annotations

from pathlib import Path
from typing import Any

import typer
import yaml
from rich.console import Console

from claimbench_benchmark.infrastructure.services.benchmark_application_factory import default_benchmark_application
from claimbench_core.infrastructure.services.samples import DEFAULT_SAMPLE_NAME, SAMPLE_NAMES, resolve_benchmark_dataset_path
from claimbench_core.infrastructure.services.settings import Settings


app = typer.Typer(help="ClaimBench benchmark execution and scoring.")
console = Console()


@app.command()
def run(
    spec: Path | None = typer.Option(None, help="Benchmark run YAML spec."),
    dataset_path: Path | None = typer.Option(None, help="Dataset JSONL path."),
    sample: str | None = typer.Option(
        None,
        help=f"Named processed sample to run ({', '.join(SAMPLE_NAMES)}). Defaults to {DEFAULT_SAMPLE_NAME}.",
    ),
    run_dir: Path | None = typer.Option(None, help="Output run directory."),
    runs_suite: str | None = typer.Option(None),
    limit: int | None = typer.Option(None),
) -> None:
    settings = Settings()
    if spec is not None:
        settings, dataset_path, run_dir = _settings_from_spec(settings, spec)
    resolved_dataset_path = resolve_benchmark_dataset_path(settings.data_root, dataset_path, sample)
    output_dir = default_benchmark_application().run(
        settings,
        dataset_path=resolved_dataset_path,
        run_dir=run_dir,
        runs_suite=runs_suite,
        limit=limit,
    )
    console.print(f"Wrote benchmark artifacts to {output_dir}")


@app.command()
def recompute_quality(run_dir: Path, dataset_path: Path = typer.Option(...)) -> None:
    output = default_benchmark_application().recompute_quality(
        dataset_path=dataset_path,
        predictions_path=run_dir / "predictions.jsonl",
        output_dir=run_dir,
    )
    console.print(f"Wrote quality artifacts to {output}")


def _settings_from_spec(settings: Settings, path: Path) -> tuple[Settings, Path | None, Path | None]:
    with path.open("r", encoding="utf-8") as file:
        payload = yaml.safe_load(file) or {}
    if not isinstance(payload, dict):
        raise typer.BadParameter(f"Benchmark spec must be a YAML mapping: {path}")

    dataset_path = _manifest_dataset_path(payload.get("dataset"))
    run_name = str(((payload.get("run") or {}) if isinstance(payload.get("run"), dict) else {}).get("name") or "")
    target = payload.get("target") if isinstance(payload.get("target"), dict) else {}
    provider = payload.get("provider") if isinstance(payload.get("provider"), dict) else {}
    updates: dict[str, Any] = {}
    if isinstance(target, dict) and target.get("model_uri"):
        updates["model_name"] = str(target["model_uri"]).removeprefix("hf://")
    if isinstance(provider, dict):
        if provider.get("name"):
            updates["inference_backend"] = str(provider["name"])
        if provider.get("base_url"):
            updates["runpod_base_url"] = str(provider["base_url"])
    configured = settings.model_copy(update=updates)
    run_dir = Path("data/benchmark-runs") / run_name if run_name else None
    return configured, dataset_path, run_dir


def _manifest_dataset_path(dataset: object) -> Path | None:
    if not isinstance(dataset, dict):
        return None
    manifest = dataset.get("manifest")
    if not manifest:
        return None
    manifest_path = Path(str(manifest))
    if manifest_path.name == "evaluation_dataset_manifest.json":
        return manifest_path.parent / "dataset.jsonl"
    return manifest_path


def main() -> None:
    app()


if __name__ == "__main__":
    main()
