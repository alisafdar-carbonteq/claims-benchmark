import marimo

__generated_with = "0.23.1"
app = marimo.App(width="full")


@app.cell
def _():
    import json
    from pathlib import Path
    from textwrap import dedent
    from typing import Any

    import marimo as mo
    import pandas as pd
    import plotly.express as px

    from claimbench.config.samples import DEFAULT_SAMPLE_NAME, sample_dataset_path
    from claimbench.use_cases.generate_comparison_plots import (
        comparison_category_e2e_quantiles_frame,
        comparison_category_frame,
        comparison_frame,
        comparison_latency_metrics_detail_frame,
        discover_complete_runs,
        select_latest_runs_by_variant,
    )
    from claimbench.utils.jsonl import read_jsonl

    return (
        Any,
        DEFAULT_SAMPLE_NAME,
        Path,
        comparison_category_e2e_quantiles_frame,
        comparison_category_frame,
        comparison_frame,
        comparison_latency_metrics_detail_frame,
        dedent,
        discover_complete_runs,
        json,
        mo,
        pd,
        px,
        read_jsonl,
        sample_dataset_path,
        select_latest_runs_by_variant,
    )


@app.cell
def _(DEFAULT_SAMPLE_NAME, Path, json, mo, sample_dataset_path):
    cli_args = mo.cli_args() if hasattr(mo, "cli_args") else {}
    report_dir = Path(__file__).resolve().parent
    config_path = Path(str(cli_args.get("config") or report_dir / "report_config.json"))
    if not config_path.is_absolute():
        config_path = (Path.cwd() / config_path).resolve(strict=False)

    report_config = json.loads(config_path.read_text()) if config_path.exists() else {}
    data_root = Path(str(cli_args.get("data-root") or report_config.get("data_root") or "data"))
    if not data_root.is_absolute():
        data_root = (Path.cwd() / data_root).resolve(strict=False)

    sample_name = str(
        cli_args.get("sample") or report_config.get("sample") or DEFAULT_SAMPLE_NAME
    ).strip()
    dataset_path_value = (
        cli_args.get("dataset-path")
        or cli_args.get("dataset_path")
        or report_config.get("dataset_path")
        or sample_dataset_path(data_root, sample_name)
    )
    dataset_path = Path(str(dataset_path_value))
    if not dataset_path.is_absolute():
        dataset_path = (Path.cwd() / dataset_path).resolve(strict=False)

    title = str(report_config.get("title") or f"ClaimBench Report - {sample_name}")

    def _resolve_bundle_path(value: str) -> Path:
        path = Path(value)
        if path.is_absolute():
            return path.resolve(strict=False)
        return (report_dir / path).resolve(strict=False)

    configured_bundles = report_config.get("bundles")
    if isinstance(configured_bundles, list) and configured_bundles:
        bundle_specs = [
            {
                "label": str(item.get("label") or Path(str(item.get("path", "."))).name),
                "path": _resolve_bundle_path(str(item.get("path", "."))),
            }
            for item in configured_bundles
            if isinstance(item, dict)
        ]
    else:
        bundle_paths = report_config.get("bundle_paths") or ["."]
        bundle_specs = [
            {
                "label": str(report_config.get("bundle_label") or Path(str(path)).name or "run suite"),
                "path": _resolve_bundle_path(str(path)),
            }
            for path in bundle_paths
        ]
    if not bundle_specs:
        bundle_specs = [{"label": report_dir.name, "path": report_dir}]
    return bundle_specs, dataset_path, sample_name, title


@app.cell
def _(Any, Path, dataset_path, pd, read_jsonl):
    SPECIAL_SAMPLE_PDF_OVERRIDES = {
        "cms-1500_04bf01ec01ef": "data/raw/sample-b/CMS-1500/3d1422432b48.pdf",
    }

    def _patient_count(ground_truth: dict[str, Any]) -> int:
        patients = ground_truth.get("patients", [])
        return len(patients) if isinstance(patients, list) else 0

    def _service_count(ground_truth: dict[str, Any]) -> int:
        patients = ground_truth.get("patients", [])
        if not isinstance(patients, list):
            return 0
        count = 0
        for patient in patients:
            if isinstance(patient, dict) and isinstance(patient.get("services"), list):
                count += len(patient["services"])
        return count

    def _dataset_rows(path: Path) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        if not path.exists():
            return rows
        for row in read_jsonl(path):
            metadata = row.get("metadata", {})
            image_paths = row.get("image_paths", [])
            if not isinstance(image_paths, list):
                image_paths = []
            source_pdf_path = metadata.get("source_pdf_path")
            override_pdf_path = SPECIAL_SAMPLE_PDF_OVERRIDES.get(str(row.get("sample_id")))
            if override_pdf_path:
                source_pdf_path = override_pdf_path
                override_render_dir = (
                    path.parent
                    / "rendered"
                    / str(row.get("category"))
                    / Path(override_pdf_path).stem
                )
                override_image_paths = sorted(override_render_dir.glob("*.png"))
                if override_image_paths:
                    image_paths = [str(image_path) for image_path in override_image_paths]
            ground_truth = row.get("ground_truth", {})
            rows.append(
                {
                    "sample_id": row.get("sample_id"),
                    "pdfClaimId": row.get("pdfClaimId"),
                    "category": row.get("category"),
                    "prompt_category": row.get("prompt_category"),
                    "document_class": metadata.get("documentClass"),
                    "raw_category": metadata.get("raw_category"),
                    "source_pdf_path": source_pdf_path,
                    "page_count": row.get("page_count") or metadata.get("page_count") or len(image_paths),
                    "image_count": len(image_paths),
                    "image_paths": image_paths,
                    "first_image_path": image_paths[0] if image_paths else None,
                    "patient_count": _patient_count(ground_truth)
                    if isinstance(ground_truth, dict)
                    else 0,
                    "service_count": _service_count(ground_truth)
                    if isinstance(ground_truth, dict)
                    else 0,
                }
            )
        return rows

    dataset_df = pd.DataFrame(_dataset_rows(dataset_path))
    if dataset_df.empty:
        sample_examples_df = pd.DataFrame()
    else:
        sample_examples_df = (
            dataset_df.sort_values(["category", "sample_id"], ignore_index=True)
            .groupby("category", sort=True)
            .head(1)
            .reset_index(drop=True)
        )
    return dataset_df, sample_examples_df


@app.cell
def _(dataset_df, dedent, mo, sample_name, title):
    sample_b_context = ""
    if sample_name == "sample-b":
        sample_b_context = """
        Sample B represents the distribution of document types processed from 3rd March
        through 1st April.

        Original timeframe distribution:

        * CMS1500 = 1877
        * CMS1450/UB-04 = 188
        * GDS = 8
        * SUWANEE_FOOT_ANKLE_SPECIALISTS = 3
        * ADAM_BRESSLER = 3
        * MANUEL_CASTRO = 1

        Sample B distribution target:

        * CMS1500 = 30
        * CMS1450/UB-04 = 30
        * GDS = 8
        * SUWANEE_FOOT_ANKLE_SPECIALISTS = 3
        * ADAM_BRESSLER = 3
        * MANUEL_CASTRO = 1
        """

    mo.md(
        dedent(
            f"""
            {title}

            This report summarizes {len(dataset_df)} documents across
            6 document categories for `{sample_name}`.

            {sample_b_context}
            """
        )
    )
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 2. Representative Document Samples

            One representative document from each category is shown below. All rendered
            pages for each selected document are included; these are the same PNG inputs
            passed to the benchmarked models.
            """
        )
    )
    return


@app.cell
def _(Path, mo, sample_examples_df):
    if sample_examples_df.empty:
        sample_gallery = mo.md("No dataset samples available.")
    else:
        sample_cards = []
        for row in sample_examples_df.to_dict("records"):
            image_paths = [
                Path(str(image_path))
                for image_path in (row.get("image_paths") or [])
            ]
            header = mo.md(
                f"""
                **{row.get('category')}**

                sample_id: `{row.get('sample_id')}`  
                pages: `{row.get('page_count')}` | patients: `{row.get('patient_count')}` |
                services: `{row.get('service_count')}`
                """
            )
            page_images = []
            for page_index, image_path in enumerate(image_paths, start=1):
                if image_path.exists():
                    page_images.append(
                        mo.image(
                            str(image_path),
                            alt=f"{row.get('category')} sample page {page_index}",
                            width="360px",
                            rounded=True,
                            caption=f"page {page_index}: {image_path.name}",
                        )
                    )
            if page_images:
                pages = mo.vstack(page_images, gap=1)
            else:
                pages = mo.md("*Rendered pages not found for this sample.*")
            sample_cards.append(mo.vstack([header, pages]))

        sample_gallery = mo.vstack(
            [
                mo.hstack(sample_cards[index : index + 2], gap=2)
                for index in range(0, len(sample_cards), 2)
            ],
            gap=2,
        )
    sample_gallery
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 3. Benchmark KPIs

            ClaimBench evaluates each model as a structured claim-extraction system: the
            output must be valid JSON, match the expected schema, fill the right fields,
            read values correctly, avoid inventing missing values, and remain practical
            on latency and cost.

            ### Quality KPIs

            - **JSON valid**: Whether the raw model response is parseable JSON.
            - **Schema valid**: Whether the parsed JSON matches the required Claim schema.
            - **Key precision**: Of the fields the model filled, how many should have been filled. Low precision means overfilling or hallucinated fields.
            - **Key recall**: Of the fields that should have been filled, how many the model found. Low recall means missing expected claim data.
            - **Key F1**: Harmonic mean of key precision and key recall. This is the best single metric for field completeness.
            - **Value similarity**: For fields present in both prediction and ground truth, how many values were correct after normalization. Missing fields are penalized by recall, not value similarity.
            - **Null specificity**: How often the model correctly left expected-null fields null. Higher is better.

            ### Latency KPIs

            - **E2E p50 / p90 / p95**: Median, 90th percentile, and 95th percentile
              end-to-end request latency. Lower is better.
            - **TTFT p50 / p90 / p95**: Time to first token percentiles. This is shown only
              for vLLM server metrics.

            Practical reading order: first check JSON/schema validity, then use Key F1
            for structure, precision/recall to separate overfilling from missing data,
            value similarity for correctness, null specificity for hallucination safety,
            and latency/cost for production feasibility.
            """
        )
    )
    return


@app.cell
def _(
    Path,
    bundle_specs,
    comparison_category_e2e_quantiles_frame,
    comparison_category_frame,
    comparison_frame,
    comparison_latency_metrics_detail_frame,
    discover_complete_runs,
    pd,
    read_jsonl,
    select_latest_runs_by_variant,
):
    multi_bundle = len(bundle_specs) > 1

    def _prefix_variant_labels(frame: pd.DataFrame, label: str) -> pd.DataFrame:
        if frame.empty:
            return frame
        frame = frame.copy()
        frame.insert(0, "bundle_label", label)
        if multi_bundle and "variant_label" in frame.columns:
            frame["variant_label"] = label + " / " + frame["variant_label"].astype(str)
        return frame

    def _category_validity_frame(run, label: str) -> pd.DataFrame:
        path = Path(run.run_dir) / "sample_metrics.jsonl"
        if not path.exists():
            return pd.DataFrame()
        rows = read_jsonl(path)
        if not rows:
            return pd.DataFrame()
        frame = pd.DataFrame(rows)
        if frame.empty or "category" not in frame.columns:
            return pd.DataFrame()
        values: list[dict[str, object]] = []
        for category, group in frame.groupby(frame["category"].astype(str), sort=False):
            row = {
                "run_id": run.run_id,
                "run_dir": str(run.run_dir),
                "model_name": str(run.run_config["model_name"]),
                "variant_label": comparison_frame([run])["variant_label"].iloc[0],
                "backend": str(run.run_config.get("inference_backend", "")),
                "category": str(category),
                "doc_count": int(len(group)),
            }
            if "json_valid" in group.columns:
                row["json_valid_rate"] = float(group["json_valid"].fillna(False).astype(bool).mean())
            if "schema_valid" in group.columns:
                row["schema_valid_rate"] = float(
                    group["schema_valid"].fillna(False).astype(bool).mean()
                )
            values.append(row)
        return _prefix_variant_labels(pd.DataFrame(values), label)

    run_frames = []
    category_frames = []
    category_validity_frames = []
    latency_detail_frames = []
    category_e2e_frames = []
    selected_counts: list[dict[str, object]] = []
    for bundle in bundle_specs:
        label = str(bundle["label"])
        path = Path(bundle["path"])
        runs = select_latest_runs_by_variant(discover_complete_runs(path))
        selected_counts.append({"bundle_label": label, "bundle_path": str(path), "selected_runs": len(runs)})
        run_frames.append(_prefix_variant_labels(comparison_frame(runs), label))
        category_frames.append(_prefix_variant_labels(comparison_category_frame(runs), label))
        for run in runs:
            category_validity_frames.append(_category_validity_frame(run, label))
        latency_detail_frames.append(
            _prefix_variant_labels(comparison_latency_metrics_detail_frame(runs), label)
        )
        category_e2e_frames.append(
            _prefix_variant_labels(comparison_category_e2e_quantiles_frame(runs), label)
        )

    comparison_runs_df = (
        pd.concat(run_frames, ignore_index=True) if run_frames else pd.DataFrame()
    )
    comparison_category_df = (
        pd.concat(category_frames, ignore_index=True) if category_frames else pd.DataFrame()
    )
    comparison_category_validity_df = (
        pd.concat(category_validity_frames, ignore_index=True)
        if category_validity_frames
        else pd.DataFrame()
    )
    comparison_latency_detail_df = (
        pd.concat(latency_detail_frames, ignore_index=True)
        if latency_detail_frames
        else pd.DataFrame()
    )
    comparison_category_e2e_quantiles_df = (
        pd.concat(category_e2e_frames, ignore_index=True)
        if category_e2e_frames
        else pd.DataFrame()
    )
    selected_bundles_df = pd.DataFrame(selected_counts)
    variant_order = (
        comparison_runs_df["variant_label"].astype(str).tolist()
        if not comparison_runs_df.empty and "variant_label" in comparison_runs_df.columns
        else []
    )
    category_order = (
        sorted(comparison_category_df["category"].dropna().astype(str).unique().tolist())
        if not comparison_category_df.empty and "category" in comparison_category_df.columns
        else []
    )
    summary_columns = [
        column
        for column in [
            "bundle_label",
            "variant_label",
            "run_id",
            "backend",
            "e2e_latency_source",
            "key_precision",
            "key_recall",
            "key_f1",
            "value_similarity_score",
            "null_hallucination_rate",
            "null_specificity",
            "e2e_latency_p50",
            "e2e_latency_p90",
            "e2e_latency_p95",
            "cost_per_doc",
        ]
        if column in comparison_runs_df.columns
    ]
    selected_runs_summary_df = (
        comparison_runs_df[summary_columns].copy()
        if not comparison_runs_df.empty
        else pd.DataFrame()
    )
    return (
        category_order,
        comparison_category_df,
        comparison_category_e2e_quantiles_df,
        comparison_category_validity_df,
        comparison_latency_detail_df,
        comparison_runs_df,
        selected_bundles_df,
        selected_runs_summary_df,
        variant_order,
    )


@app.cell
def _(comparison_runs_df, variant_order):
    MODEL_COLOR_PALETTES = {
        "gemini": ["#1E3A8A", "#38BDF8", "#2563EB", "#93C5FD"],
        "gemma_31b": ["#064E3B", "#84CC16", "#059669", "#A3E635"],
        "gemma_e4b": ["#831843", "#FF69B4", "#BE185D", "#FFB6C1"],
        "qianfan": ["#7C2D12", "#F59E0B", "#C2410C", "#FACC15"],
        "glm": ["#3B0764", "#C084FC", "#7C3AED", "#D946EF"],
        "other": ["#7F1D1D", "#FB7185", "#DC2626", "#FCA5A5"],
    }

    def _model_color_key(model_name: object, variant_label: object) -> str:
        text = f"{model_name} {variant_label}".lower()
        if "gemini" in text:
            return "gemini"
        if "gemma" in text and ("31b" in text or "31-b" in text):
            return "gemma_31b"
        if "gemma" in text and ("e4b" in text or "4b" in text):
            return "gemma_e4b"
        if "qianfan" in text:
            return "qianfan"
        if "glm" in text:
            return "glm"
        return "other"

    variant_color_map: dict[str, str] = {}
    if not comparison_runs_df.empty:
        run_lookup = {
            str(row["variant_label"]): row
            for row in comparison_runs_df.to_dict("records")
            if row.get("variant_label") is not None
        }
        group_counts = {key: 0 for key in MODEL_COLOR_PALETTES}
        for _variant_label in variant_order:
            _row = run_lookup.get(str(_variant_label), {})
            group = _model_color_key(_row.get("model_name"), _variant_label)
            palette = MODEL_COLOR_PALETTES[group]
            variant_color_map[str(_variant_label)] = palette[group_counts[group] % len(palette)]
            group_counts[group] += 1
    return (variant_color_map,)


@app.cell
def _(mo):
    def full_table(frame, *, max_height: int = 520):
        if getattr(frame, "empty", True):
            return mo.md("No rows available.")
        return mo.ui.table(
            frame,
            pagination=False,
            selection=None,
            max_height=max_height,
        )

    return (full_table,)


@app.cell
def _(dedent, mo, selected_runs_summary_df):
    mo.md(
        dedent(
            f"""
            ## Selected Model Variants

            The report uses the latest complete run per model configuration variant.
            Current selected variants: **{len(selected_runs_summary_df)}**.
            """
        )
    )
    return


@app.cell
def _(full_table, selected_bundles_df):
    full_table(selected_bundles_df, max_height=260)
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 4. Category Quality by Model Variant

            These charts show category-level quality. Each bar is the average score for one
            category within one model variant. Higher is better for validity and quality
            metrics. Colors are kept consistent by model family across charts.
            """
        )
    )
    return


@app.cell
def _(category_order, comparison_category_validity_df, mo, px, variant_color_map, variant_order):
    if (
        comparison_category_validity_df.empty
        or "json_valid_rate" not in comparison_category_validity_df.columns
    ):
        _output = mo.md("No category JSON validity metrics available.")
    else:
        _figure = px.bar(
            comparison_category_validity_df,
            x="category",
            y="json_valid_rate",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category validity - JSON valid rate",
            labels={
                "category": "Document category",
                "json_valid_rate": "JSON valid rate",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_validity_df, mo, px, variant_color_map, variant_order):
    if (
        comparison_category_validity_df.empty
        or "schema_valid_rate" not in comparison_category_validity_df.columns
    ):
        _output = mo.md("No category schema validity metrics available.")
    else:
        _figure = px.bar(
            comparison_category_validity_df,
            x="category",
            y="schema_valid_rate",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category validity - schema valid rate",
            labels={
                "category": "Document category",
                "schema_valid_rate": "Schema valid rate",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_df, mo, px, variant_color_map, variant_order):
    if comparison_category_df.empty:
        _output = mo.md("No category quality metrics available.")
    else:
        _figure = px.bar(
            comparison_category_df,
            x="category",
            y="key_precision",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category quality - key precision",
            labels={
                "category": "Document category",
                "key_precision": "Key precision",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_df, mo, px, variant_color_map, variant_order):
    if comparison_category_df.empty:
        _output = mo.md("No category quality metrics available.")
    else:
        _figure = px.bar(
            comparison_category_df,
            x="category",
            y="key_recall",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category quality - key recall",
            labels={
                "category": "Document category",
                "key_recall": "Key recall",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_df, mo, px, variant_color_map, variant_order):
    if comparison_category_df.empty:
        _output = mo.md("No category quality metrics available.")
    else:
        _figure = px.bar(
            comparison_category_df,
            x="category",
            y="key_f1",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category quality - key F1",
            labels={
                "category": "Document category",
                "key_f1": "Key F1",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_df, mo, px, variant_color_map, variant_order):
    if comparison_category_df.empty:
        _output = mo.md("No category quality metrics available.")
    else:
        _figure = px.bar(
            comparison_category_df,
            x="category",
            y="value_similarity_score",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Category quality - value similarity",
            labels={
                "category": "Document category",
                "value_similarity_score": "Value similarity",
                "variant_label": "Model variant",
            },
            category_orders={"category": category_order, "variant_label": variant_order},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-30)
        _output = _figure
    _output
    return


@app.cell
def _(category_order, comparison_category_df, mo, px, variant_color_map, variant_order):
    if comparison_category_df.empty or "null_specificity" not in comparison_category_df.columns:
        _output = mo.md("No null specificity metrics available.")
    else:
        _frame = comparison_category_df.dropna(subset=["null_specificity"])
        if _frame.empty:
            _output = mo.md("No null specificity metrics available.")
        else:
            _figure = px.bar(
                _frame,
                x="category",
                y="null_specificity",
                color="variant_label",
                color_discrete_map=variant_color_map,
                barmode="group",
                title="Category quality - null specificity",
                labels={
                    "category": "Document category",
                    "null_specificity": "Null specificity",
                    "variant_label": "Model variant",
                },
                category_orders={"category": category_order, "variant_label": variant_order},
            )
            _figure.update_layout(template="plotly_white", height=560)
            _figure.update_yaxes(range=[0, 1.05])
            _figure.update_xaxes(tickangle=-30)
            _output = _figure
    _output
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 5. Macro Quality Scores

            A **macro score** first computes the metric within each document category, then
            averages those category scores. Macro averaging prevents large categories from
            dominating the overall model score.
            """
        )
    )
    return


@app.cell
def _(comparison_runs_df, mo, px, variant_color_map, variant_order):
    metric_fields = [
        field
        for field in [
            "key_precision",
            "key_recall",
            "key_f1",
            "value_similarity_score",
            "null_specificity",
        ]
        if field in comparison_runs_df.columns
    ]
    if comparison_runs_df.empty or not metric_fields:
        _output = mo.md("No macro quality metrics available.")
    else:
        _long_df = comparison_runs_df.melt(
            id_vars=["variant_label", "backend", "run_id"],
            value_vars=metric_fields,
            var_name="metric",
            value_name="score",
        )
        _long_df["metric"] = _long_df["metric"].replace(
            {
                "key_precision": "Key precision",
                "key_recall": "Key recall",
                "key_f1": "Key F1",
                "value_similarity_score": "Value similarity",
                "null_specificity": "Null specificity",
            }
        )
        _figure = px.bar(
            _long_df,
            x="metric",
            y="score",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Overall macro quality by model variant",
            hover_data=["backend", "run_id"],
            labels={
                "metric": "Quality metric",
                "score": "Global macro score",
                "variant_label": "Model variant",
            },
            category_orders={
                "variant_label": variant_order,
                "metric": [
                    "Key precision",
                    "Key recall",
                    "Key F1",
                    "Value similarity",
                    "Null specificity",
                ],
            },
        )
        _figure.update_layout(template="plotly_white", height=560)
        _figure.update_yaxes(range=[0, 1.05])
        _figure.update_xaxes(tickangle=-15)
        _output = _figure
    _output
    return


@app.cell
def _(comparison_runs_df, full_table):
    full_table(
        comparison_runs_df[
            [
                column
                for column in [
                    "variant_label",
                    "key_precision",
                    "key_recall",
                    "key_f1",
                    "value_similarity_score",
                    "null_specificity",
                ]
                if column in comparison_runs_df.columns
            ]
        ],
        max_height=520,
    )
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 6. Overall E2E Latency

            This section uses p50, p90, and p95 latency over the full benchmark run.
            """
        )
    )
    return


@app.cell
def _(comparison_runs_df, mo, px, variant_color_map, variant_order):
    latency_fields = [
        field
        for field in ["e2e_latency_p50", "e2e_latency_p90", "e2e_latency_p95"]
        if field in comparison_runs_df.columns
    ]
    if comparison_runs_df.empty or not latency_fields:
        _output = mo.md("No E2E latency metrics available.")
    else:
        _long_df = comparison_runs_df.melt(
            id_vars=["variant_label", "backend", "run_id", "e2e_latency_source"],
            value_vars=latency_fields,
            var_name="quantile",
            value_name="seconds",
        )
        _long_df["quantile"] = _long_df["quantile"].str.replace("e2e_latency_", "")
        _figure = px.bar(
            _long_df,
            x="quantile",
            y="seconds",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="Overall E2E latency p50 / p90 / p95",
            hover_data=["backend", "e2e_latency_source", "run_id"],
            labels={
                "quantile": "Quantile",
                "seconds": "Seconds",
                "variant_label": "Model variant",
            },
            category_orders={"variant_label": variant_order, "quantile": ["p50", "p90", "p95"]},
        )
        _figure.update_layout(template="plotly_white", height=560)
        _output = _figure
    _output
    return


@app.cell
def _(comparison_latency_detail_df, dedent, mo, px, variant_color_map, variant_order):
    if not comparison_latency_detail_df.empty and "backend" in comparison_latency_detail_df.columns:
        vllm_ttft_df = comparison_latency_detail_df[
            comparison_latency_detail_df["backend"].astype(str) == "openai_vllm"
        ].copy()
    else:
        vllm_ttft_df = comparison_latency_detail_df
    if vllm_ttft_df.empty:
        _output = mo.md(
            dedent(
                r"""
                ### vLLM TTFT

                No vLLM TTFT metrics are available for the selected runs.
                """
            )
        )
    else:
        ttft_long_df = vllm_ttft_df.melt(
            id_vars=["variant_label", "backend", "run_id"],
            value_vars=["server_ttft_p50", "server_ttft_p90", "server_ttft_p95"],
            var_name="quantile",
            value_name="seconds",
        )
        ttft_long_df["quantile"] = ttft_long_df["quantile"].str.replace("server_ttft_", "")
        ttft_plot_df = ttft_long_df.dropna(subset=["seconds"])
        ttft_variant_order = [
            variant_label
            for variant_label in variant_order
            if variant_label in set(ttft_plot_df["variant_label"].astype(str))
        ]
        _figure = px.bar(
            ttft_plot_df,
            x="quantile",
            y="seconds",
            color="variant_label",
            color_discrete_map=variant_color_map,
            barmode="group",
            title="vLLM TTFT p50 / p90 / p95",
            hover_data=["run_id"],
            labels={
                "quantile": "Quantile",
                "seconds": "Seconds",
                "variant_label": "vLLM model variant",
            },
            category_orders={
                "variant_label": ttft_variant_order,
                "quantile": ["p50", "p90", "p95"],
            },
        )
        _figure.update_layout(template="plotly_white", height=500)
        _output = mo.vstack(
            [
                mo.md(
                    "### vLLM TTFT\n\nTTFT is shown only for vLLM variants because Google GenAI does not return TTFT."
                ),
                _figure,
            ]
        )
    _output
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## 7. Per-Category E2E Latency

            These charts compute p50, p90, and p95 per category from per-sample latencies.
            Each model family is rendered separately, and each quantile gets a separate
            full-width grouped bar chart.
            """
        )
    )
    return


@app.cell
def _(
    category_order,
    comparison_category_e2e_quantiles_df,
    mo,
    px,
    variant_color_map,
    variant_order,
):
    if comparison_category_e2e_quantiles_df.empty:
        category_e2e_long_df = comparison_category_e2e_quantiles_df
    else:
        category_e2e_long_df = comparison_category_e2e_quantiles_df.melt(
            id_vars=["variant_label", "backend", "model_name", "category", "e2e_latency_kind"],
            value_vars=["e2e_latency_p50", "e2e_latency_p90", "e2e_latency_p95"],
            var_name="quantile",
            value_name="seconds",
        )
        category_e2e_long_df["quantile"] = category_e2e_long_df["quantile"].str.replace(
            "e2e_latency_",
            "",
        )

        def model_family(model_name: str, variant_label: str) -> str:
            model = model_name.lower()
            if "gemini" in model:
                return "Gemini"
            if "gemma" in model:
                return "Gemma"
            if "qianfan" in model:
                return "Qianfan-OCR"
            if "glm" in model:
                return "GLM-OCR"
            return variant_label

        category_e2e_long_df["model_family"] = [
            model_family(str(model_name), str(variant_label))
            for model_name, variant_label in zip(
                category_e2e_long_df["model_name"],
                category_e2e_long_df["variant_label"],
                strict=True,
            )
        ]

    category_e2e_family_order = []
    if not category_e2e_long_df.empty:
        for variant_label in variant_order:
            matches = category_e2e_long_df[
                category_e2e_long_df["variant_label"].astype(str) == str(variant_label)
            ]
            if matches.empty:
                continue
            family = str(matches["model_family"].iloc[0])
            if family not in category_e2e_family_order:
                category_e2e_family_order.append(family)
        for family in category_e2e_long_df["model_family"].dropna().astype(str).unique():
            if family not in category_e2e_family_order:
                category_e2e_family_order.append(family)

    def category_e2e_family_bar_section(family: str):
        if category_e2e_long_df.empty:
            return mo.md("")
        family_frame = category_e2e_long_df[
            category_e2e_long_df["model_family"] == family
        ].dropna(subset=["seconds"]).copy()
        if family_frame.empty:
            return mo.md("")
        family_variant_order = [
            variant_label
            for variant_label in variant_order
            if variant_label in set(family_frame["variant_label"].astype(str))
        ]
        _outputs = [mo.md(f"### {family}")]
        for quantile in ["p50", "p90", "p95"]:
            quantile_frame = family_frame[family_frame["quantile"] == quantile]
            if quantile_frame.empty:
                continue
            _figure = px.bar(
                quantile_frame,
                x="category",
                y="seconds",
                color="variant_label",
                color_discrete_map=variant_color_map,
                barmode="group",
                title=f"{family} per-category E2E latency {quantile}",
                hover_data=["backend", "e2e_latency_kind", "model_name"],
                labels={
                    "category": "Document category",
                    "seconds": "Seconds",
                    "variant_label": "Model variant",
                },
                category_orders={
                    "category": category_order,
                    "variant_label": family_variant_order,
                },
            )
            _figure.update_layout(
                template="plotly_white",
                height=430,
                bargap=0.18,
                bargroupgap=0.06,
                showlegend=len(family_variant_order) > 1,
                margin={"l": 30, "r": 30, "t": 70, "b": 90},
            )
            _figure.update_xaxes(tickangle=-30)
            _outputs.append(_figure)
        return mo.vstack(_outputs) if len(_outputs) > 1 else mo.md("")

    return category_e2e_family_bar_section, category_e2e_family_order


@app.cell
def _(category_e2e_family_bar_section, category_e2e_family_order, mo):
    if not category_e2e_family_order:
        _output = mo.md("No per-category E2E latency values available.")
    else:
        _output = mo.vstack(
            [
                category_e2e_family_bar_section(family)
                for family in category_e2e_family_order
            ]
        )
    _output
    return


@app.cell
def _(dedent, mo):
    mo.md(
        dedent(
            r"""
            ## Analysis Tables

            These tables remain available for follow-up investigation or AI-assisted notebook
            edits:

            - `comparison_runs_df`: global macro quality, cost/doc, and overall E2E latency.
            - `comparison_category_df`: category-level quality metrics.
            - `comparison_latency_detail_df`: latency metrics from each run's `latency_metrics.json`.
            - `comparison_category_e2e_quantiles_df`: per-category E2E p50/p90/p95.
            - `dataset_df`: dataset inventory and rendered-image metadata.
            """
        )
    )
    return


if __name__ == "__main__":
    app.run()
