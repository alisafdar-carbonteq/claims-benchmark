from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import orjson
import pandas as pd


QUALITY_FIELDS = (
    ("key_precision", "Key Precision"),
    ("key_recall", "Key Recall"),
    ("key_f1", "Key F1"),
    ("value_similarity_score", "Value Similarity"),
)
LATENCY_QUANTILES = ("p50", "p90", "p95")
REQUIRED_RUN_FILES = (
    "run_config.json",
    "global_metrics.json",
    "latency_metrics.json",
    "cost_metrics.json",
)
OUTPUT_FILES = (
    "comparison_summary.csv",
    "category_comparison_summary.csv",
    "quality_key_precision.png",
    "quality_key_recall.png",
    "quality_key_f1.png",
    "quality_value_similarity_score.png",
    "quality_global_summary.png",
    "quality_by_category_key_precision.png",
    "quality_by_category_key_recall.png",
    "quality_by_category_key_f1.png",
    "quality_by_category_value_similarity_score.png",
    "latency_e2e_p50_p90_p95.png",
    "cost_per_doc.png",
)
LEGACY_OUTPUT_FILES = ("latency_ttft_p50_p90_p95.png",)
MODEL_LABELS = {
    "zai-org/GLM-OCR": "GLM-OCR",
    "baidu/Qianfan-OCR": "Qianfan-OCR",
}


@dataclass(frozen=True)
class CompletedRun:
    run_id: str
    run_dir: Path
    run_config: dict[str, Any]
    global_metrics: dict[str, Any]
    latency_metrics: dict[str, Any]
    cost_metrics: dict[str, Any]
    category_metrics: pd.DataFrame | None = None


def generate_comparison_plots(
    *,
    runs_dir: Path | str = "data/runs",
    output_dir: Path | str = "data/runs/comparison_plots",
    overwrite: bool = False,
) -> list[Path]:
    runs = select_latest_runs_by_model(discover_complete_runs(Path(runs_dir)))
    if not runs:
        raise ValueError(f"No complete benchmark runs found in {runs_dir}")

    output = Path(output_dir)
    _prepare_output_dir(output, overwrite=overwrite)

    frame = comparison_frame(runs)
    summary_path = output / "comparison_summary.csv"
    frame.to_csv(summary_path, index=False)
    category_frame = comparison_category_frame(runs)
    category_summary_path = output / "category_comparison_summary.csv"
    category_frame.to_csv(category_summary_path, index=False)

    saved = [summary_path, category_summary_path]
    for field, label in QUALITY_FIELDS:
        saved.append(
            _single_metric_bar_plot(
                frame=frame,
                value_field=field,
                ylabel="Global macro score",
                title=f"Global Macro {label}",
                output_path=output / f"quality_{field}.png",
                higher_is_better=True,
                y_limit=(0.0, 1.0),
                value_format="{:.3f}",
            )
        )

    saved.append(_quality_summary_plot(frame, output / "quality_global_summary.png"))
    for field, label in QUALITY_FIELDS:
        saved.append(
            _category_quality_grouped_plot(
                frame=category_frame,
                value_field=field,
                ylabel="Category macro score",
                title=f"{label} by Category",
                output_path=output / f"quality_by_category_{field}.png",
            )
        )
    saved.append(
        _latency_grouped_plot(
            frame=frame,
            metric_prefix="e2e_latency",
            title="E2E Latency",
            output_path=output / "latency_e2e_p50_p90_p95.png",
        )
    )
    saved.append(
        _single_metric_bar_plot(
            frame=frame,
            value_field="cost_per_doc",
            ylabel="USD / doc",
            title="Cost Per Document",
            output_path=output / "cost_per_doc.png",
            higher_is_better=False,
            value_format="${:.4g}",
        )
    )

    return [path for path in saved if path.exists()]


def discover_complete_runs(runs_dir: Path) -> list[CompletedRun]:
    if not runs_dir.exists():
        return []

    complete_runs: list[CompletedRun] = []
    for run_dir in sorted(path for path in runs_dir.iterdir() if path.is_dir()):
        loaded = _load_required_run_files(run_dir)
        if loaded is None:
            continue
        run_config, global_metrics, latency_metrics, cost_metrics = loaded
        if not isinstance(run_config.get("model_name"), str):
            continue
        complete_runs.append(
            CompletedRun(
                run_id=run_dir.name,
                run_dir=run_dir,
                run_config=run_config,
                global_metrics=global_metrics,
                latency_metrics=latency_metrics,
                cost_metrics=cost_metrics,
                category_metrics=_load_category_metrics(run_dir),
            )
        )
    return complete_runs


def select_latest_runs_by_model(runs: list[CompletedRun]) -> list[CompletedRun]:
    latest: dict[str, CompletedRun] = {}
    for run in runs:
        model_name = str(run.run_config["model_name"])
        current = latest.get(model_name)
        if current is None or run.run_id > current.run_id:
            latest[model_name] = run
    return sorted(latest.values(), key=lambda run: run.run_id)


def comparison_frame(runs: list[CompletedRun]) -> pd.DataFrame:
    rows = [_comparison_row(run) for run in runs]
    return pd.DataFrame(rows)


def comparison_category_frame(runs: list[CompletedRun]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        if run.category_metrics is None:
            continue
        rows.extend(_comparison_category_rows(run))
    return pd.DataFrame(rows)


def comparison_warnings(frame: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    required_fields = [
        *(field for field, _label in QUALITY_FIELDS),
        "e2e_latency_p50",
        "e2e_latency_p90",
        "e2e_latency_p95",
        "cost_per_doc",
    ]
    for row in frame.to_dict("records"):
        model_label = row.get("model_label") or row.get("model_name")
        run_id = row.get("run_id")
        for field in required_fields:
            if pd.isna(row.get(field)):
                warnings.append(f"{model_label} ({run_id}) is missing {field}")
    return warnings


def _comparison_row(run: CompletedRun) -> dict[str, Any]:
    model_name = str(run.run_config["model_name"])
    backend = _backend(run)
    overall_macro = run.global_metrics.get("overall_macro", {})
    e2e_latency, e2e_source = _e2e_latency_summary(run)

    row: dict[str, Any] = {
        "run_id": run.run_id,
        "run_dir": str(run.run_dir),
        "model_name": model_name,
        "model_label": _model_label(model_name),
        "backend": backend,
        "e2e_latency_source": e2e_source,
        "cost_per_doc": _float_or_none(run.cost_metrics.get("cost_per_doc")),
    }
    if isinstance(overall_macro, dict):
        for field, _label in QUALITY_FIELDS:
            row[field] = _float_or_none(overall_macro.get(field))

    for quantile in LATENCY_QUANTILES:
        row[f"e2e_latency_{quantile}"] = _float_or_none(e2e_latency.get(quantile))

    return row


def _comparison_category_rows(run: CompletedRun) -> list[dict[str, Any]]:
    if run.category_metrics is None:
        return []

    model_name = str(run.run_config["model_name"])
    rows: list[dict[str, Any]] = []
    for source in run.category_metrics.to_dict("records"):
        category = source.get("category")
        if not isinstance(category, str) or not category.strip():
            continue
        row: dict[str, Any] = {
            "run_id": run.run_id,
            "run_dir": str(run.run_dir),
            "model_name": model_name,
            "model_label": _model_label(model_name),
            "backend": _backend(run),
            "category": category,
            "doc_count": _float_or_none(source.get("doc_count")),
        }
        for field, _label in QUALITY_FIELDS:
            row[field] = _float_or_none(source.get(field))
        rows.append(row)
    return rows


def _e2e_latency_summary(run: CompletedRun) -> tuple[dict[str, Any], str]:
    backend = _backend(run)
    if backend == "google_gemini":
        field = "client_e2e_latency_s"
        return _summary_or_empty(run.latency_metrics.get(field)), field

    field = "server_e2e_latency_s"
    server_summary = _summary_or_empty(run.latency_metrics.get(field))
    if server_summary:
        return server_summary, field

    fallback = "client_e2e_latency_s"
    return _summary_or_empty(run.latency_metrics.get(fallback)), fallback


def _summary_or_empty(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}
    if all(value.get(quantile) is None for quantile in LATENCY_QUANTILES):
        return {}
    return value


def _backend(run: CompletedRun) -> str:
    backend = run.run_config.get("inference_backend")
    if isinstance(backend, str) and backend.strip():
        return backend.strip()
    pricing_mode = run.cost_metrics.get("pricing_mode")
    if pricing_mode == "google_generative_ai_token_usage":
        return "google_gemini"
    return "openai_vllm"


def _model_label(model_name: str) -> str:
    if model_name in MODEL_LABELS:
        return MODEL_LABELS[model_name]
    if "/" in model_name:
        return model_name.rsplit("/", 1)[-1]
    return model_name


def _load_required_run_files(
    run_dir: Path,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]] | None:
    values: list[dict[str, Any]] = []
    for filename in REQUIRED_RUN_FILES:
        path = run_dir / filename
        if not path.exists():
            return None
        try:
            value = orjson.loads(path.read_bytes())
        except orjson.JSONDecodeError:
            return None
        if not isinstance(value, dict):
            return None
        values.append(value)
    return values[0], values[1], values[2], values[3]


def _load_category_metrics(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "category_metrics.csv"
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path)
    except (OSError, pd.errors.ParserError):
        return None
    if "category" not in frame.columns:
        return None
    return frame


def _prepare_output_dir(output_dir: Path, *, overwrite: bool) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing_outputs = [output_dir / filename for filename in OUTPUT_FILES if (output_dir / filename).exists()]
    if existing_outputs and not overwrite:
        names = ", ".join(path.name for path in existing_outputs)
        raise FileExistsError(
            f"Comparison outputs already exist in {output_dir}: {names}. "
            "Use --overwrite to replace them."
        )
    if overwrite:
        for path in existing_outputs:
            path.unlink()
        for filename in LEGACY_OUTPUT_FILES:
            legacy_path = output_dir / filename
            if legacy_path.exists():
                legacy_path.unlink()


def _single_metric_bar_plot(
    *,
    frame: pd.DataFrame,
    value_field: str,
    ylabel: str,
    title: str,
    output_path: Path,
    higher_is_better: bool,
    value_format: str,
    y_limit: tuple[float, float] | None = None,
) -> Path:
    plot_frame = frame.dropna(subset=[value_field]).copy()
    figure, axis = plt.subplots(figsize=(10, 5.5))
    values = plot_frame[value_field].astype(float).tolist()
    colors = _bar_colors(values, higher_is_better=higher_is_better)
    bars = axis.bar(plot_frame["model_label"].astype(str), values, color=colors)
    axis.set_ylabel(ylabel)
    axis.set_title(title)
    axis.tick_params(axis="x", rotation=25)
    if y_limit is not None:
        axis.set_ylim(*y_limit)
    axis.grid(axis="y", alpha=0.25)
    _annotate_bars(axis, bars, values, value_format=value_format)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _category_quality_grouped_plot(
    *,
    frame: pd.DataFrame,
    value_field: str,
    ylabel: str,
    title: str,
    output_path: Path,
) -> Path:
    if frame.empty or value_field not in frame.columns:
        _empty_plot(title=title, message="No category metrics available", output_path=output_path)
        return output_path

    plot_frame = frame.dropna(subset=[value_field]).copy()
    if plot_frame.empty:
        _empty_plot(title=title, message=f"No {value_field} values available", output_path=output_path)
        return output_path

    categories = sorted(plot_frame["category"].astype(str).unique())
    model_labels = _ordered_model_labels(plot_frame)
    pivot = (
        plot_frame.pivot_table(
            index="category",
            columns="model_label",
            values=value_field,
            aggfunc="first",
        )
        .reindex(index=categories, columns=model_labels)
        .astype(float)
    )

    figure_width = max(11.0, len(categories) * 1.3)
    figure, axis = plt.subplots(figsize=(figure_width, 6.2))
    x_positions = list(range(len(categories)))
    width = min(0.8 / max(len(model_labels), 1), 0.24)
    start_offset = -width * (len(model_labels) - 1) / 2

    colors = plt.get_cmap("tab10").colors
    for index, model_label in enumerate(model_labels):
        values = [_float_or_nan(value) for value in pivot[model_label].tolist()]
        positions = [x + start_offset + index * width for x in x_positions]
        bars = axis.bar(
            positions,
            values,
            width=width,
            label=model_label,
            color=colors[index % len(colors)],
        )
        _annotate_bars(axis, bars, values, value_format="{:.2f}")

    axis.set_xticks(x_positions)
    axis.set_xticklabels(categories, rotation=30, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, 1.08)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncols=min(len(model_labels), 3))
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _quality_summary_plot(frame: pd.DataFrame, output_path: Path) -> Path:
    labels = frame["model_label"].astype(str).tolist()
    x_positions = list(range(len(labels)))
    width = 0.18
    offsets = (-1.5 * width, -0.5 * width, 0.5 * width, 1.5 * width)
    figure, axis = plt.subplots(figsize=(12, 5.5))
    for offset, (field, label) in zip(offsets, QUALITY_FIELDS, strict=True):
        values = [_float_or_nan(value) for value in frame[field].tolist()]
        axis.bar([x + offset for x in x_positions], values, width=width, label=label)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("Global macro score")
    axis.set_ylim(0, 1)
    axis.set_title("Global Quality Metrics")
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncols=2)
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _latency_grouped_plot(
    *,
    frame: pd.DataFrame,
    metric_prefix: str,
    title: str,
    output_path: Path,
) -> Path:
    fields = [f"{metric_prefix}_{quantile}" for quantile in LATENCY_QUANTILES]
    plot_frame = frame.dropna(subset=fields, how="all").copy()
    labels = plot_frame["model_label"].astype(str).tolist()
    x_positions = list(range(len(labels)))
    width = 0.24
    offsets = (-width, 0.0, width)
    figure, axis = plt.subplots(figsize=(11, 5.5))
    for offset, quantile, field in zip(offsets, LATENCY_QUANTILES, fields, strict=True):
        values = [_float_or_nan(value) for value in plot_frame[field].tolist()]
        axis.bar([x + offset for x in x_positions], values, width=width, label=quantile)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("seconds")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _bar_colors(values: list[float], *, higher_is_better: bool) -> list[str]:
    if not values:
        return []
    best = max(values) if higher_is_better else min(values)
    return ["#0b6bcb" if value == best else "#9aa7b2" for value in values]


def _annotate_bars(axis: Any, bars: Any, values: list[float], *, value_format: str) -> None:
    for bar, value in zip(bars, values, strict=True):
        if pd.isna(value):
            continue
        axis.text(
            bar.get_x() + bar.get_width() / 2,
            value,
            value_format.format(value),
            ha="center",
            va="bottom",
            fontsize=9,
        )


def _empty_plot(*, title: str, message: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(10, 5.5))
    axis.set_title(title)
    axis.text(0.5, 0.5, message, ha="center", va="center", transform=axis.transAxes)
    axis.set_axis_off()
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)


def _ordered_model_labels(frame: pd.DataFrame) -> list[str]:
    labels: list[str] = []
    for value in frame["model_label"].astype(str).tolist():
        if value not in labels:
            labels.append(value)
    return labels


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _float_or_nan(value: Any) -> float:
    parsed = _float_or_none(value)
    return float("nan") if parsed is None else parsed
