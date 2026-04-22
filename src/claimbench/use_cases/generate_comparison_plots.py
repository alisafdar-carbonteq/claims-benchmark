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
    ("null_hallucination_rate", "Null Hallucination Rate"),
    ("null_specificity", "Null Specificity"),
)
REQUIRED_QUALITY_FIELDS = (
    "key_precision",
    "key_recall",
    "key_f1",
    "value_similarity_score",
)
LOWER_IS_BETTER_FIELDS = {"null_hallucination_rate"}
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
    "quality_null_hallucination_rate.png",
    "quality_null_specificity.png",
    "quality_global_summary.png",
    "quality_by_category_key_precision.png",
    "quality_by_category_key_recall.png",
    "quality_by_category_key_f1.png",
    "quality_by_category_value_similarity_score.png",
    "quality_by_category_null_hallucination_rate.png",
    "quality_by_category_null_specificity.png",
    "latency_p50_p90_p95.png",
    "latency_by_category.png",
    "cost_per_doc.png",
)
LEGACY_OUTPUT_FILES = (
    "latency_ttft_p50_p90_p95.png",
    "latency_e2e_p50_p90_p95.png",
)
MODEL_LABELS = {
    "zai-org/GLM-OCR": "GLM-OCR",
    "baidu/Qianfan-OCR": "Qianfan-OCR",
}
GOOGLE_BACKENDS = {"google_genai", "google_gemini"}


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
    runs = select_latest_runs_by_variant(discover_complete_runs(Path(runs_dir)))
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
    latency_category_frame = comparison_category_latency_frame(runs)

    saved = [summary_path, category_summary_path]
    for field, label in QUALITY_FIELDS:
        saved.append(
            _single_metric_bar_plot(
                frame=frame,
                label_column="variant_label",
                value_field=field,
                ylabel="Global macro score",
                title=f"Global Macro {label}",
                output_path=output / f"quality_{field}.png",
                higher_is_better=field not in LOWER_IS_BETTER_FIELDS,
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
                ordered_labels=_ordered_variant_labels(runs),
            )
        )
    saved.append(
        _latency_grouped_plot(
            frame=frame,
            label_column="variant_label",
            metric_prefix="e2e_latency",
            title="Latency",
            output_path=output / "latency_p50_p90_p95.png",
        )
    )
    saved.append(
        _category_latency_grouped_plot(
            frame=latency_category_frame,
            ordered_labels=_ordered_variant_labels(runs),
            output_path=output / "latency_by_category.png",
        )
    )
    saved.append(
        _single_metric_bar_plot(
            frame=frame,
            label_column="variant_label",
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


def run_variant_key(run: CompletedRun) -> str:
    """Stable key for a benchmark configuration (model + dataset + toggles)."""
    cfg = run.run_config
    dataset = str(cfg.get("dataset", "")).strip()
    model = str(cfg.get("model_name", ""))
    backend = _backend(run)
    parts: list[str] = [dataset, model, backend]
    model_lower = model.lower()

    if _is_google_backend(backend):
        parts.append(_google_thinking_key(cfg))
    elif backend == "openai_vllm":
        if "qianfan" in model_lower:
            if cfg.get("qianfan_thinking_active") or cfg.get("qianfan_thinking_mode"):
                parts.append("thinking")
            else:
                parts.append("no-thinking")
        elif "gemma" in model_lower:
            gm = cfg.get("gemma_thinking_mode")
            if gm is True:
                parts.append("thinking")
            elif gm is False:
                parts.append("no-thinking")
    return "|".join(parts)


def variant_label(run: CompletedRun) -> str:
    """Human-readable label for charts (includes recorded thinking config when known)."""
    cfg = run.run_config
    model_name = str(cfg["model_name"])
    base = _model_label(model_name)
    backend = _backend(run)
    model_lower = model_name.lower()

    if _is_google_backend(backend):
        thinking_label = _google_thinking_label(cfg)
        return f"{base} ({thinking_label})" if thinking_label else base

    if "qianfan" in model_lower:
        if cfg.get("qianfan_thinking_active") or cfg.get("qianfan_thinking_mode"):
            return f"{base} (thinking)"
        return f"{base} (no thinking)"

    if "gemma" in model_lower:
        gm = cfg.get("gemma_thinking_mode")
        if gm is True:
            return f"{base} (thinking)"
        if gm is False:
            return f"{base} (no thinking)"

    return base


def _variant_sort_key(run: CompletedRun) -> tuple:
    """Order variants: GLM, Gemma, Qianfan, Gemini, then others; then by label."""
    model = str(run.run_config.get("model_name", "")).lower()
    backend = _backend(run)
    label = variant_label(run).lower()

    if "glm-ocr" in model or model.startswith("zai-org/"):
        bucket = 0
    elif "gemma" in model:
        bucket = 1
    elif "qianfan" in model:
        bucket = 2
    elif _is_google_backend(backend) or "gemini" in model:
        bucket = 3
    else:
        bucket = 4
    return (bucket, model, label)


def select_latest_runs_by_variant(runs: list[CompletedRun]) -> list[CompletedRun]:
    """Keep the newest run per configuration variant (not only per model name)."""
    latest: dict[str, CompletedRun] = {}
    for run in runs:
        key = run_variant_key(run)
        current = latest.get(key)
        if current is None or run.run_id > current.run_id:
            latest[key] = run
    return sorted(latest.values(), key=_variant_sort_key)


def select_latest_runs_by_model(runs: list[CompletedRun]) -> list[CompletedRun]:
    """Deprecated: use select_latest_runs_by_variant (same implementation)."""
    return select_latest_runs_by_variant(runs)


def _ordered_variant_labels(runs: list[CompletedRun]) -> list[str]:
    return [variant_label(run) for run in runs]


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


def comparison_category_latency_frame(runs: list[CompletedRun]) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for run in runs:
        rows.extend(_comparison_category_latency_rows(run))
    return pd.DataFrame(rows)


def _latency_json_quantiles(metrics: dict[str, Any], key: str) -> dict[str, float | None]:
    block = metrics.get(key)
    if not isinstance(block, dict):
        return {quantile: None for quantile in LATENCY_QUANTILES}
    return {quantile: _float_or_none(block.get(quantile)) for quantile in LATENCY_QUANTILES}


def comparison_latency_metrics_detail_frame(runs: list[CompletedRun]) -> pd.DataFrame:
    """Per-variant quantiles from each run's ``latency_metrics.json`` (server + client blocks)."""
    rows: list[dict[str, Any]] = []
    for run in runs:
        lm = run.latency_metrics
        vl = variant_label(run)
        backend = _backend(run)
        se = _latency_json_quantiles(lm, "server_e2e_latency_s")
        st = _latency_json_quantiles(lm, "server_ttft_s")
        sq = _latency_json_quantiles(lm, "server_queue_s")
        ce = _latency_json_quantiles(lm, "client_e2e_latency_s")
        row: dict[str, Any] = {
            "run_id": run.run_id,
            "variant_label": vl,
            "backend": backend,
            "model_name": str(run.run_config["model_name"]),
        }
        for quantile in LATENCY_QUANTILES:
            row[f"server_e2e_{quantile}"] = se[quantile]
            row[f"server_ttft_{quantile}"] = st[quantile]
            row[f"server_queue_{quantile}"] = sq[quantile]
            row[f"client_e2e_{quantile}"] = ce[quantile]
        rows.append(row)
    return pd.DataFrame(rows)


def comparison_category_e2e_quantiles_frame(runs: list[CompletedRun]) -> pd.DataFrame:
    """Per (variant, category) p50/p90/p95 of the benchmark E2E latency column.

    Uses ``server_e2e_latency_s`` for ``openai_vllm`` and ``client_e2e_latency_s`` for
    Google GenAI runs (with the same client fallback as category mean latency when server
    is missing). If a quality-only regeneration rewrote ``sample_metrics.jsonl`` without
    latency columns, falls back to per-sample latency stored in ``predictions.jsonl``.
    """
    rows: list[dict[str, Any]] = []
    for run in runs:
        frame = _load_latency_sample_frame(run)
        if frame is None or frame.empty or "category" not in frame.columns:
            continue
        backend = _backend(run)
        primary = "client_e2e_latency_s" if _is_google_backend(backend) else "server_e2e_latency_s"
        fallback = "client_e2e_latency_s"
        vl = variant_label(run)
        for category, group in frame.groupby(frame["category"].astype(str), sort=False):
            series = _latency_series(group, primary=primary, fallback=fallback)
            if series.empty:
                continue
            rows.append(
                {
                    "variant_label": vl,
                    "backend": backend,
                    "model_name": str(run.run_config["model_name"]),
                    "category": str(category),
                    "e2e_latency_p50": float(series.quantile(0.5)),
                    "e2e_latency_p90": float(series.quantile(0.9)),
                    "e2e_latency_p95": float(series.quantile(0.95)),
                    "e2e_latency_kind": "client_e2e" if _is_google_backend(backend) else "server_e2e",
                }
            )
    return pd.DataFrame(rows)


def comparison_warnings(frame: pd.DataFrame) -> list[str]:
    warnings: list[str] = []
    required_fields = [
        *REQUIRED_QUALITY_FIELDS,
        "e2e_latency_p50",
        "e2e_latency_p90",
        "e2e_latency_p95",
        "cost_per_doc",
    ]
    for row in frame.to_dict("records"):
        label = row.get("variant_label") or row.get("model_label") or row.get("model_name")
        run_id = row.get("run_id")
        for field in required_fields:
            if pd.isna(row.get(field)):
                warnings.append(f"{label} ({run_id}) is missing {field}")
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
        "variant_key": run_variant_key(run),
        "variant_label": variant_label(run),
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
            "variant_key": run_variant_key(run),
            "variant_label": variant_label(run),
            "backend": _backend(run),
            "category": category,
            "doc_count": _float_or_none(source.get("doc_count")),
        }
        for field, _label in QUALITY_FIELDS:
            row[field] = _float_or_none(source.get(field))
        rows.append(row)
    return rows


def _comparison_category_latency_rows(run: CompletedRun) -> list[dict[str, Any]]:
    frame = _load_latency_sample_frame(run)
    if frame is None or frame.empty or "category" not in frame.columns:
        return []

    backend = _backend(run)
    primary = "client_e2e_latency_s" if _is_google_backend(backend) else "server_e2e_latency_s"
    fallback = "client_e2e_latency_s"

    vl = variant_label(run)
    rows: list[dict[str, Any]] = []
    for category, group in frame.groupby(frame["category"].astype(str), sort=False):
        series = _latency_series(group, primary=primary, fallback=fallback)
        if series.empty:
            continue
        rows.append(
            {
                "run_id": run.run_id,
                "variant_key": run_variant_key(run),
                "variant_label": vl,
                "model_name": str(run.run_config["model_name"]),
                "backend": backend,
                "category": str(category),
                "latency_s": float(series.mean()),
            }
        )
    return rows


def _e2e_latency_summary(run: CompletedRun) -> tuple[dict[str, Any], str]:
    backend = _backend(run)
    if _is_google_backend(backend):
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
        return "google_genai"
    return "openai_vllm"


def _is_google_backend(backend: str) -> bool:
    return backend.strip().lower() in GOOGLE_BACKENDS


def _google_thinking_key(config: dict[str, Any]) -> str:
    level = _string_or_none(config.get("google_thinking_level")) or _string_or_none(
        config.get("gemini_thinking_level")
    )
    if level:
        return f"think-{level.lower()}"
    return "no-thinking-config"


def _google_thinking_label(config: dict[str, Any]) -> str:
    level = _string_or_none(config.get("google_thinking_level")) or _string_or_none(
        config.get("gemini_thinking_level")
    )
    if level:
        normalized = level.lower()
        model = str(config.get("model_name") or "").lower()
        if "gemma" in model:
            if normalized == "minimal":
                return "no thinking"
            if normalized == "high":
                return "thinking"
        return f"think {normalized}"
    return ""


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


def _load_sample_metrics_jsonl(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "sample_metrics.jsonl"
    if not path.exists():
        return None
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return None
    if not lines:
        return None
    rows = [orjson.loads(line) for line in lines]
    return pd.DataFrame(rows)


def _load_latency_sample_frame(run: CompletedRun) -> pd.DataFrame | None:
    """Load per-sample latency rows, falling back to predictions when needed."""
    frame = _load_sample_metrics_jsonl(run.run_dir)
    backend = _backend(run)
    primary = "client_e2e_latency_s" if _is_google_backend(backend) else "server_e2e_latency_s"
    fallback = "client_e2e_latency_s"
    if _has_latency_data(frame, primary) or _has_latency_data(frame, fallback):
        return frame

    prediction_frame = _load_prediction_latency_jsonl(run.run_dir)
    if _has_latency_data(prediction_frame, primary) or _has_latency_data(prediction_frame, fallback):
        return prediction_frame
    return frame


def _load_prediction_latency_jsonl(run_dir: Path) -> pd.DataFrame | None:
    path = run_dir / "predictions.jsonl"
    if not path.exists():
        return None
    try:
        lines = [line for line in path.read_text().splitlines() if line.strip()]
    except OSError:
        return None
    rows: list[dict[str, Any]] = []
    for line in lines:
        row = orjson.loads(line)
        metadata = row.get("metadata")
        server_metrics = row.get("server_metrics")
        metadata = metadata if isinstance(metadata, dict) else {}
        server_metrics = server_metrics if isinstance(server_metrics, dict) else {}
        rows.append(
            {
                "sample_id": row.get("sample_id"),
                "category": row.get("category"),
                "client_e2e_latency_s": metadata.get("client_e2e_latency_s"),
                "server_e2e_latency_s": server_metrics.get("server_e2e_latency_s"),
            }
        )
    return pd.DataFrame(rows)


def _has_latency_data(frame: pd.DataFrame | None, column: str) -> bool:
    return frame is not None and column in frame.columns and frame[column].notna().any()


def _latency_series(group: pd.DataFrame, *, primary: str, fallback: str) -> pd.Series:
    series = group[primary].dropna() if primary in group.columns else pd.Series(dtype="float64")
    if series.empty and fallback in group.columns and primary != fallback:
        return group[fallback].dropna()
    return series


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
    label_column: str = "variant_label",
    value_field: str,
    ylabel: str,
    title: str,
    output_path: Path,
    higher_is_better: bool,
    value_format: str,
    y_limit: tuple[float, float] | None = None,
) -> Path:
    plot_frame = frame.dropna(subset=[value_field]).copy()
    figure, axis = plt.subplots(figsize=(max(10.0, 0.45 * len(plot_frame)), 5.5))
    values = plot_frame[value_field].astype(float).tolist()
    colors = _bar_colors(values, higher_is_better=higher_is_better)
    x_labels = plot_frame[label_column].astype(str).tolist()
    bars = axis.bar(x_labels, values, color=colors)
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
    label_column: str = "variant_label",
    ordered_labels: list[str] | None = None,
) -> Path:
    if frame.empty or value_field not in frame.columns:
        _empty_plot(title=title, message="No category metrics available", output_path=output_path)
        return output_path

    plot_frame = frame.dropna(subset=[value_field, label_column]).copy()
    if plot_frame.empty:
        _empty_plot(title=title, message=f"No {value_field} values available", output_path=output_path)
        return output_path

    categories = sorted(plot_frame["category"].astype(str).unique())
    labels_in_data = sorted(plot_frame[label_column].astype(str).unique())
    if ordered_labels:
        bar_labels = [label for label in ordered_labels if label in labels_in_data]
        if not bar_labels:
            bar_labels = labels_in_data
    else:
        bar_labels = labels_in_data

    pivot = (
        plot_frame.pivot_table(
            index="category",
            columns=label_column,
            values=value_field,
            aggfunc="first",
        )
        .reindex(index=categories, columns=bar_labels)
        .astype(float)
    )

    figure_width = max(11.0, len(categories) * 1.3)
    figure, axis = plt.subplots(figsize=(figure_width, 6.2))
    x_positions = list(range(len(categories)))
    width = min(0.8 / max(len(bar_labels), 1), 0.24)
    start_offset = -width * (len(bar_labels) - 1) / 2

    colors = plt.get_cmap("tab10").colors
    for index, bar_label in enumerate(bar_labels):
        values = [_float_or_nan(value) for value in pivot[bar_label].tolist()]
        positions = [x + start_offset + index * width for x in x_positions]
        bars = axis.bar(
            positions,
            values,
            width=width,
            label=bar_label,
            color=colors[index % len(colors)],
        )
        _annotate_bars(axis, bars, values, value_format="{:.2f}")

    axis.set_xticks(x_positions)
    axis.set_xticklabels(categories, rotation=30, ha="right")
    axis.set_ylabel(ylabel)
    axis.set_ylim(0, 1.08)
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncols=min(len(bar_labels), 3))
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _category_latency_grouped_plot(
    *,
    frame: pd.DataFrame,
    ordered_labels: list[str],
    output_path: Path,
    label_column: str = "variant_label",
) -> Path:
    title = "Latency by Category"
    if frame.empty or "latency_s" not in frame.columns:
        _empty_plot(title=title, message="No sample_metrics.jsonl latency data", output_path=output_path)
        return output_path

    plot_frame = frame.dropna(subset=["latency_s", label_column]).copy()
    if plot_frame.empty:
        _empty_plot(title=title, message="No per-category latency values", output_path=output_path)
        return output_path

    categories = sorted(plot_frame["category"].astype(str).unique())
    labels_in_data = sorted(plot_frame[label_column].astype(str).unique())
    bar_labels = [label for label in ordered_labels if label in labels_in_data]
    if not bar_labels:
        bar_labels = labels_in_data

    pivot = (
        plot_frame.pivot_table(
            index="category",
            columns=label_column,
            values="latency_s",
            aggfunc="first",
        )
        .reindex(index=categories, columns=bar_labels)
        .astype(float)
    )

    figure_width = max(11.0, len(categories) * 1.35)
    figure, axis = plt.subplots(figsize=(figure_width, 6.2))
    x_positions = list(range(len(categories)))
    width = min(0.8 / max(len(bar_labels), 1), 0.22)
    start_offset = -width * (len(bar_labels) - 1) / 2

    colors = plt.get_cmap("tab10").colors
    for index, bar_label in enumerate(bar_labels):
        values = [_float_or_nan(value) for value in pivot[bar_label].tolist()]
        positions = [x + start_offset + index * width for x in x_positions]
        bars = axis.bar(
            positions,
            values,
            width=width,
            label=bar_label,
            color=colors[index % len(colors)],
        )
        _annotate_bars(axis, bars, values, value_format="{:.2f}")

    axis.set_xticks(x_positions)
    axis.set_xticklabels(categories, rotation=30, ha="right")
    axis.set_ylabel("Latency (s)")
    axis.set_title(title)
    axis.grid(axis="y", alpha=0.25)
    axis.legend(ncols=min(len(bar_labels), 3))
    figure.tight_layout()
    figure.savefig(output_path, dpi=180)
    plt.close(figure)
    return output_path


def _quality_summary_plot(frame: pd.DataFrame, output_path: Path) -> Path:
    label_column = "variant_label" if "variant_label" in frame.columns else "model_label"
    labels = frame[label_column].astype(str).tolist()
    x_positions = list(range(len(labels)))
    fields = [(field, label) for field, label in QUALITY_FIELDS if field in frame.columns]
    if not fields:
        _empty_plot(title="Global Quality Metrics", message="No quality metrics", output_path=output_path)
        return output_path
    width = min(0.8 / max(len(fields), 1), 0.18)
    start_offset = -width * (len(fields) - 1) / 2
    figure, axis = plt.subplots(figsize=(max(12.0, 0.55 * len(labels)), 5.5))
    for index, (field, label) in enumerate(fields):
        offset = start_offset + index * width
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
    label_column: str = "variant_label",
    metric_prefix: str,
    title: str,
    output_path: Path,
) -> Path:
    fields = [f"{metric_prefix}_{quantile}" for quantile in LATENCY_QUANTILES]
    plot_frame = frame.dropna(subset=fields, how="all").copy()
    if label_column not in plot_frame.columns:
        label_column = "model_label"
    labels = plot_frame[label_column].astype(str).tolist()
    x_positions = list(range(len(labels)))
    width = 0.24
    offsets = (-width, 0.0, width)
    figure, axis = plt.subplots(figsize=(max(11.0, 0.55 * len(labels)), 5.5))
    for offset, quantile, field in zip(offsets, LATENCY_QUANTILES, fields, strict=True):
        values = [_float_or_nan(value) for value in plot_frame[field].tolist()]
        axis.bar([x + offset for x in x_positions], values, width=width, label=quantile)
    axis.set_xticks(x_positions)
    axis.set_xticklabels(labels, rotation=25, ha="right")
    axis.set_ylabel("Latency (s)")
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


def _float_or_none(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _string_or_none(value: Any) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _float_or_nan(value: Any) -> float:
    parsed = _float_or_none(value)
    return float("nan") if parsed is None else parsed
