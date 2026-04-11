from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


def generate_plots(run_dir: Path | str) -> list[Path]:
    base = Path(run_dir)
    plots_dir = base / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)

    category_csv = base / "category_metrics.csv"
    global_json = base / "global_metrics.json"
    latency_json = base / "latency_metrics.json"
    cost_json = base / "cost_metrics.json"

    saved: list[Path] = []
    if category_csv.exists():
        category_metrics = pd.read_csv(category_csv)
        saved.append(_bar_plot(category_metrics, "category", "key_f1", plots_dir / "key_f1_by_category.png"))
        saved.append(
            _bar_plot(
                category_metrics,
                "category",
                "value_similarity_score",
                plots_dir / "value_similarity_by_category.png",
            )
        )

    latency_metrics = _read_json(latency_json)
    if latency_metrics:
        saved.append(_latency_plot(latency_metrics, plots_dir / "latency_p90_p95.png"))

    global_metrics = _read_json(global_json)
    cost_metrics = _read_json(cost_json)
    if global_metrics and latency_metrics:
        saved.append(
            _single_scatter(
                x=_latency_p95(latency_metrics),
                y=global_metrics.get("overall_macro", {}).get("key_f1"),
                xlabel="Server e2e p95 latency (s)",
                ylabel="Overall macro key F1",
                title="Quality vs Latency",
                output_path=plots_dir / "quality_vs_latency.png",
            )
        )
    if global_metrics and cost_metrics:
        saved.append(
            _single_scatter(
                x=cost_metrics.get("cost_per_doc"),
                y=global_metrics.get("overall_macro", {}).get("key_f1"),
                xlabel="Cost per document (USD)",
                ylabel="Overall macro key F1",
                title="Quality vs Cost",
                output_path=plots_dir / "quality_vs_cost.png",
            )
        )

    return [path for path in saved if path.exists()]


def _bar_plot(frame: pd.DataFrame, x_field: str, y_field: str, output_path: Path) -> Path:
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(frame[x_field].astype(str), frame[y_field].astype(float))
    axis.set_xlabel(x_field)
    axis.set_ylabel(y_field)
    axis.set_ylim(0, 1)
    axis.tick_params(axis="x", rotation=35)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _latency_plot(latency_metrics: dict[str, Any], output_path: Path) -> Path:
    labels: list[str] = []
    p90_values: list[float] = []
    p95_values: list[float] = []
    for field, summary in latency_metrics.items():
        if not isinstance(summary, dict):
            continue
        p90 = summary.get("p90")
        p95 = summary.get("p95")
        if p90 is None and p95 is None:
            continue
        labels.append(field.replace("server_", "").replace("_s", ""))
        p90_values.append(float(p90 or 0.0))
        p95_values.append(float(p95 or 0.0))

    figure, axis = plt.subplots(figsize=(10, 5))
    x_positions = range(len(labels))
    axis.bar([x - 0.2 for x in x_positions], p90_values, width=0.4, label="p90")
    axis.bar([x + 0.2 for x in x_positions], p95_values, width=0.4, label="p95")
    axis.set_xticks(list(x_positions))
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("seconds")
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _single_scatter(
    *,
    x: float | int | None,
    y: float | int | None,
    xlabel: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> Path:
    figure, axis = plt.subplots(figsize=(6, 5))
    if x is not None and y is not None:
        axis.scatter([float(x)], [float(y)])
    axis.set_xlabel(xlabel)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _latency_p95(latency_metrics: dict[str, Any]) -> float | None:
    e2e = latency_metrics.get("server_e2e_latency_s")
    if isinstance(e2e, dict):
        value = e2e.get("p95")
        return float(value) if value is not None else None
    return None


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    return value if isinstance(value, dict) else {}
