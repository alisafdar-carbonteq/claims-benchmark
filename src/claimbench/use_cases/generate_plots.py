from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


LEGACY_PLOTS = ("quality_vs_latency.png", "quality_vs_cost.png")
GLOBAL_QUALITY_FIELDS = (
    ("key_precision", "Key precision"),
    ("key_recall", "Key recall"),
    ("key_f1", "Key F1"),
    ("value_similarity_score", "Value similarity"),
)
CLIENT_LATENCY_PLOT_FIELDS = (
    ("client_e2e_latency_s", "Client E2E"),
    ("client_ttft_s", "Client TTFT"),
    ("client_decode_s", "Client Decode"),
)
SERVER_LATENCY_PLOT_FIELDS = (
    ("server_e2e_latency_s", "Server E2E"),
    ("server_ttft_s", "Server TTFT"),
    ("server_prefill_s", "Server Prefill"),
    ("server_decode_s", "Server Decode"),
)
COST_FIELDS = (
    ("benchmark_run_cost_usd", "Run cost"),
    ("cost_per_doc", "Cost / doc"),
    ("cost_per_1k_output_tokens", "Cost / 1k output tokens"),
    ("cost_per_1k_billable_output_tokens", "Cost / 1k billable output tokens"),
)


def generate_plots(run_dir: Path | str) -> list[Path]:
    base = Path(run_dir)
    plots_dir = base / "plots"
    plots_dir.mkdir(parents=True, exist_ok=True)
    _cleanup_legacy_plots(plots_dir)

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

    global_metrics = _read_json(global_json)
    if global_metrics:
        saved.append(_global_quality_plot(global_metrics, plots_dir / "global_quality_metrics.png"))

    latency_metrics = _read_json(latency_json)
    if latency_metrics:
        saved.append(_latency_plot(latency_metrics, plots_dir / "latency_p90_p95.png"))

    cost_metrics = _read_json(cost_json)
    if cost_metrics:
        saved.append(_cost_plot(cost_metrics, plots_dir / "cost_summary.png"))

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


def _global_quality_plot(global_metrics: dict[str, Any], output_path: Path) -> Path:
    overall_macro = global_metrics.get("overall_macro", {})
    labels: list[str] = []
    values: list[float] = []
    if isinstance(overall_macro, dict):
        for field, label in GLOBAL_QUALITY_FIELDS:
            value = overall_macro.get(field)
            if value is not None:
                labels.append(label)
                values.append(float(value))

    figure, axis = plt.subplots(figsize=(8, 5))
    bars = axis.bar(labels, values)
    axis.set_ylabel("score")
    axis.set_ylim(0, 1)
    axis.set_title("Overall Macro Quality")
    axis.tick_params(axis="x", rotation=20)
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            min(value + 0.02, 0.98),
            f"{value:.3f}",
            ha="center",
            va="bottom",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _latency_plot(latency_metrics: dict[str, Any], output_path: Path) -> Path:
    latency_mode = latency_metrics.get("latency_mode")
    fields = (
        CLIENT_LATENCY_PLOT_FIELDS
        if latency_mode == "google_generative_ai_client_streaming"
        else SERVER_LATENCY_PLOT_FIELDS
    )
    labels, p50_values, p90_values, p95_values = _latency_values(latency_metrics, fields)
    if not labels and fields == SERVER_LATENCY_PLOT_FIELDS:
        fields = CLIENT_LATENCY_PLOT_FIELDS
        labels, p50_values, p90_values, p95_values = _latency_values(latency_metrics, fields)

    figure, axis = plt.subplots(figsize=(10, 5))
    x_positions = list(range(len(labels)))
    axis.bar([x - 0.25 for x in x_positions], p50_values, width=0.25, label="p50")
    axis.bar(x_positions, p90_values, width=0.25, label="p90")
    axis.bar([x + 0.25 for x in x_positions], p95_values, width=0.25, label="p95")
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, rotation=35, ha="right")
    axis.set_ylabel("seconds")
    title = "Client Latency" if fields == CLIENT_LATENCY_PLOT_FIELDS else "vLLM Server Latency"
    axis.set_title(title)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _latency_values(
    latency_metrics: dict[str, Any],
    fields: tuple[tuple[str, str], ...],
) -> tuple[list[str], list[float], list[float], list[float]]:
    labels: list[str] = []
    p50_values: list[float] = []
    p90_values: list[float] = []
    p95_values: list[float] = []
    for field, label in fields:
        summary = latency_metrics.get(field)
        if not isinstance(summary, dict):
            continue
        p50 = summary.get("p50")
        p90 = summary.get("p90")
        p95 = summary.get("p95")
        if p50 is None and p90 is None and p95 is None:
            continue
        labels.append(label)
        p50_values.append(float(p50 or 0.0))
        p90_values.append(float(p90 or 0.0))
        p95_values.append(float(p95 or 0.0))
    return labels, p50_values, p90_values, p95_values


def _cost_plot(cost_metrics: dict[str, Any], output_path: Path) -> Path:
    labels: list[str] = []
    values: list[float] = []
    for field, label in COST_FIELDS:
        value = cost_metrics.get(field)
        if value is not None:
            labels.append(label)
            values.append(float(value))

    figure, axis = plt.subplots(figsize=(8, 4.5))
    bars = axis.barh(labels, values)
    axis.set_xlabel("USD")
    axis.set_title("Cost Summary")
    for bar, value in zip(bars, values, strict=True):
        axis.text(
            value,
            bar.get_y() + bar.get_height() / 2,
            f" ${value:.6g}",
            va="center",
            ha="left",
        )
    figure.tight_layout()
    figure.savefig(output_path, dpi=160)
    plt.close(figure)
    return output_path


def _cleanup_legacy_plots(plots_dir: Path) -> None:
    for filename in LEGACY_PLOTS:
        path = plots_dir / filename
        if path.exists():
            path.unlink()


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as file:
        value = json.load(file)
    return value if isinstance(value, dict) else {}
