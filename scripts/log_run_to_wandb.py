from __future__ import annotations

from numbers import Real
from pathlib import Path
from typing import Any

import orjson
import pandas as pd
import typer
from rich.console import Console


app = typer.Typer(help="Log a completed ClaimBench run directory to Weights & Biases.")
console = Console()


@app.command()
def main(
    run_dir: Path = typer.Argument(..., help="ClaimBench run directory."),
    project: str = typer.Option("claimbench-sft", help="W&B project name."),
    name: str | None = typer.Option(None, help="Optional W&B run name."),
    entity: str | None = typer.Option(None, help="Optional W&B entity/team."),
    artifact: bool = typer.Option(True, help="Upload the full run directory as an artifact."),
) -> None:
    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError("Install `wandb` to log ClaimBench runs.") from exc

    if not run_dir.exists():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")

    config = _read_json(run_dir / "run_config.json")
    run = wandb.init(
        project=project,
        entity=entity,
        name=name or run_dir.name,
        config=config,
        job_type="claimbench-eval",
    )
    try:
        metrics = _collect_metrics(run_dir)
        wandb.log(metrics)
        if artifact:
            run_artifact = wandb.Artifact(run_dir.name, type="claimbench-run")
            run_artifact.add_dir(str(run_dir))
            wandb.log_artifact(run_artifact)
        console.print(f"Logged {len(metrics)} metric(s) from {run_dir} to W&B run {run.name}")
    finally:
        run.finish()


def _collect_metrics(run_dir: Path) -> dict[str, float | int]:
    metrics: dict[str, float | int] = {}
    global_metrics = _read_json(run_dir / "global_metrics.json")
    metrics.update(_flatten_numeric(global_metrics, prefix="global"))

    latency_path = run_dir / "latency_metrics.json"
    if latency_path.exists():
        metrics.update(_flatten_numeric(_read_json(latency_path), prefix="latency"))

    cost_path = run_dir / "cost_metrics.json"
    if cost_path.exists():
        metrics.update(_flatten_numeric(_read_json(cost_path), prefix="cost"))

    category_path = run_dir / "category_metrics.csv"
    if category_path.exists():
        category_rows = pd.read_csv(category_path).to_dict(orient="records")
        for row in category_rows:
            category = str(row.get("category") or "unknown")
            for key, value in row.items():
                if key == "category" or not _is_number(value):
                    continue
                metrics[f"category/{category}/{key}"] = float(value)
    return metrics


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    value = orjson.loads(path.read_bytes())
    if not isinstance(value, dict):
        return {}
    return value


def _flatten_numeric(value: Any, *, prefix: str) -> dict[str, float | int]:
    flattened: dict[str, float | int] = {}
    if isinstance(value, dict):
        for key, nested in value.items():
            flattened.update(_flatten_numeric(nested, prefix=f"{prefix}/{key}"))
        return flattened
    if _is_number(value):
        flattened[prefix] = value
    return flattened


def _is_number(value: Any) -> bool:
    return isinstance(value, Real) and not isinstance(value, bool)


if __name__ == "__main__":
    app()
