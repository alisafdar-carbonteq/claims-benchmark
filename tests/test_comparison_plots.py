from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from claimbench.use_cases.generate_comparison_plots import (
    comparison_category_e2e_quantiles_frame,
    comparison_category_frame,
    comparison_frame,
    discover_complete_runs,
    generate_comparison_plots,
    run_variant_key,
    select_latest_runs_by_variant,
)


def test_selects_latest_complete_run_per_model_and_skips_incomplete(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir / "20260101_000000", model_name="model-a", key_f1=0.1)
    _write_run(runs_dir / "20260102_000000", model_name="model-a", key_f1=0.9)
    _write_run(runs_dir / "20260103_000000", model_name="model-b", key_f1=0.5)
    _write_json(runs_dir / "20260104_000000" / "run_config.json", {"model_name": "model-c"})

    runs = discover_complete_runs(runs_dir)
    latest = select_latest_runs_by_variant(runs)

    assert [run.run_id for run in latest] == ["20260102_000000", "20260103_000000"]
    frame = comparison_frame(latest)
    assert frame.loc[frame["model_name"] == "model-a", "key_f1"].item() == 0.9
    assert "model-c" not in set(frame["model_name"])


def test_selects_distinct_qianfan_thinking_variants(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="baidu/Qianfan-OCR",
        key_f1=0.5,
        run_config_extra={"qianfan_thinking_mode": False},
    )
    _write_run(
        runs_dir / "20260102_000000",
        model_name="baidu/Qianfan-OCR",
        key_f1=0.9,
        run_config_extra={"qianfan_thinking_mode": True, "qianfan_thinking_active": True},
    )

    runs = discover_complete_runs(runs_dir)
    latest = select_latest_runs_by_variant(runs)
    assert len(latest) == 2
    keys = {run_variant_key(run) for run in latest}
    assert len(keys) == 2


def test_latency_extraction_uses_backend_appropriate_fields(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="zai-org/GLM-OCR",
        backend="openai_vllm",
        server_e2e_p95=10,
        client_e2e_p95=99,
    )
    _write_run(
        runs_dir / "20260102_000000",
        model_name="gemini-3-flash-preview",
        backend="google_genai",
        server_e2e_p95=99,
        client_e2e_p95=20,
    )

    frame = comparison_frame(select_latest_runs_by_variant(discover_complete_runs(runs_dir)))
    glm = frame.loc[frame["model_name"] == "zai-org/GLM-OCR"].iloc[0]
    gemini = frame.loc[frame["model_name"] == "gemini-3-flash-preview"].iloc[0]

    assert glm["e2e_latency_source"] == "server_e2e_latency_s"
    assert glm["e2e_latency_p95"] == 10
    assert gemini["e2e_latency_source"] == "client_e2e_latency_s"
    assert gemini["e2e_latency_p95"] == 20


def test_category_quality_extraction_reads_category_metrics_csv(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir / "20260101_000000", model_name="model-a", key_f1=0.8)

    frame = comparison_category_frame(discover_complete_runs(runs_dir))

    assert set(frame["category"]) == {"cms-1450", "gds"}
    cms = frame.loc[frame["category"] == "cms-1450"].iloc[0]
    assert cms["model_name"] == "model-a"
    assert cms["key_f1"] == 0.8
    assert cms["value_similarity_score"] == 0.8
    assert "null_hallucination_rate" in frame.columns


def test_comparison_extracts_null_quality_metrics_when_present(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="model-a",
        key_f1=0.8,
        null_hallucination_rate=0.25,
        null_specificity=0.75,
    )

    runs = discover_complete_runs(runs_dir)
    frame = comparison_frame(select_latest_runs_by_variant(runs))
    row = frame.iloc[0]

    assert row["null_hallucination_rate"] == 0.25
    assert row["null_specificity"] == 0.75


def test_selects_distinct_google_gemma_thinking_level_variants(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="gemma-4-31b-it",
        backend="google_genai",
        run_config_extra={"google_thinking_level": "minimal"},
    )
    _write_run(
        runs_dir / "20260102_000000",
        model_name="gemma-4-31b-it",
        backend="google_genai",
        run_config_extra={"google_thinking_level": "high"},
    )

    runs = select_latest_runs_by_variant(discover_complete_runs(runs_dir))
    frame = comparison_frame(runs)

    assert len(runs) == 2
    assert set(frame["variant_label"]) == {
        "gemma-4-31b-it (no thinking)",
        "gemma-4-31b-it (thinking)",
    }


def test_legacy_google_gemini_runs_remain_readable(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="gemini-3-flash-preview",
        backend="google_gemini",
        client_e2e_p95=20,
        run_config_extra={"gemini_thinking_level": "medium"},
    )

    frame = comparison_frame(select_latest_runs_by_variant(discover_complete_runs(runs_dir)))
    row = frame.iloc[0]

    assert row["variant_label"] == "gemini-3-flash-preview (think medium)"
    assert row["e2e_latency_source"] == "client_e2e_latency_s"
    assert row["e2e_latency_p95"] == 20


def test_category_e2e_quantiles_fall_back_to_prediction_latency(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    run_dir = runs_dir / "20260101_000000"
    _write_run(
        run_dir,
        model_name="gemma-4-31b-it",
        backend="google_genai",
        run_config_extra={"google_thinking_level": "minimal"},
    )
    (run_dir / "sample_metrics.jsonl").write_text(
        '{"sample_id":"doc1","category":"cms-1450","key_f1":1.0}\n'
        '{"sample_id":"doc2","category":"cms-1450","key_f1":1.0}\n'
    )
    (run_dir / "predictions.jsonl").write_bytes(
        b"".join(
            orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE)
            for row in [
                {
                    "sample_id": "doc1",
                    "category": "cms-1450",
                    "metadata": {"client_e2e_latency_s": 10.0},
                    "server_metrics": {"server_e2e_latency_s": None},
                },
                {
                    "sample_id": "doc2",
                    "category": "cms-1450",
                    "metadata": {"client_e2e_latency_s": 20.0},
                    "server_metrics": {"server_e2e_latency_s": None},
                },
            ]
        )
    )

    runs = select_latest_runs_by_variant(discover_complete_runs(runs_dir))
    frame = comparison_category_e2e_quantiles_frame(runs)
    row = frame.iloc[0]

    assert row["variant_label"] == "gemma-4-31b-it (no thinking)"
    assert row["e2e_latency_kind"] == "client_e2e"
    assert row["e2e_latency_p50"] == 15.0


def test_generate_comparison_plots_writes_expected_outputs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "comparison"
    _write_run(runs_dir / "20260101_000000", model_name="zai-org/GLM-OCR")
    _write_run(
        runs_dir / "20260102_000000",
        model_name="gemini-3-flash-preview",
        backend="google_genai",
        client_e2e_p95=12,
    )

    outputs = generate_comparison_plots(
        runs_dir=runs_dir,
        output_dir=output_dir,
        overwrite=False,
    )

    names = {path.name for path in outputs}
    assert "comparison_summary.csv" in names
    assert "category_comparison_summary.csv" in names
    assert "quality_key_precision.png" in names
    assert "quality_key_recall.png" in names
    assert "quality_key_f1.png" in names
    assert "quality_value_similarity_score.png" in names
    assert "quality_null_hallucination_rate.png" in names
    assert "quality_null_specificity.png" in names
    assert "quality_global_summary.png" in names
    assert "quality_by_category_key_precision.png" in names
    assert "quality_by_category_key_recall.png" in names
    assert "quality_by_category_key_f1.png" in names
    assert "quality_by_category_value_similarity_score.png" in names
    assert "quality_by_category_null_hallucination_rate.png" in names
    assert "quality_by_category_null_specificity.png" in names
    assert "latency_p50_p90_p95.png" in names
    assert "latency_by_category.png" in names
    assert "cost_per_doc.png" in names
    assert (output_dir / "comparison_summary.csv").read_text().startswith("run_id,")
    assert (output_dir / "category_comparison_summary.csv").read_text().startswith("run_id,")


def _write_run(
    run_dir: Path,
    *,
    model_name: str,
    backend: str = "openai_vllm",
    key_f1: float = 0.7,
    server_e2e_p95: float = 3.0,
    client_e2e_p95: float = 4.0,
    run_config_extra: dict[str, Any] | None = None,
    null_hallucination_rate: float | None = None,
    null_specificity: float | None = None,
) -> None:
    cfg: dict[str, Any] = {
        "model_name": model_name,
        "inference_backend": backend,
        "dataset": "sample-b",
    }
    if run_config_extra:
        cfg.update(run_config_extra)
    _write_json(run_dir / "run_config.json", cfg)
    overall_macro = {
        "key_precision": key_f1,
        "key_recall": key_f1,
        "key_f1": key_f1,
        "value_similarity_score": key_f1,
    }
    category_header = "key_precision,key_recall,key_f1,value_similarity_score,category,doc_count,tp,fp,fn\n"
    category_rows = (
        f"{key_f1},{key_f1},{key_f1},{key_f1},cms-1450,1,1,0,0\n"
        f"{key_f1 / 2},{key_f1 / 2},{key_f1 / 2},{key_f1 / 2},gds,1,1,0,0\n"
    )
    if null_hallucination_rate is not None and null_specificity is not None:
        overall_macro["null_hallucination_rate"] = null_hallucination_rate
        overall_macro["null_specificity"] = null_specificity
        category_header = (
            "key_precision,key_recall,key_f1,value_similarity_score,"
            "null_hallucination_rate,null_specificity,category,doc_count,tp,fp,fn\n"
        )
        category_rows = (
            f"{key_f1},{key_f1},{key_f1},{key_f1},{null_hallucination_rate},"
            f"{null_specificity},cms-1450,1,1,0,0\n"
            f"{key_f1 / 2},{key_f1 / 2},{key_f1 / 2},{key_f1 / 2},"
            f"{null_hallucination_rate},{null_specificity},gds,1,1,0,0\n"
        )

    _write_json(run_dir / "global_metrics.json", {"overall_macro": overall_macro})
    _write_json(
        run_dir / "latency_metrics.json",
        {
            "server_e2e_latency_s": _summary(server_e2e_p95),
            "client_e2e_latency_s": _summary(client_e2e_p95),
        },
    )
    _write_json(
        run_dir / "cost_metrics.json",
        {
            "cost_per_doc": 0.1,
        },
    )
    (run_dir / "category_metrics.csv").write_text(category_header + category_rows)
    (run_dir / "sample_metrics.jsonl").write_text(
        '{"category":"cms-1450","server_e2e_latency_s":2.0}\n'
        '{"category":"gds","server_e2e_latency_s":4.0}\n'
    )


def _summary(p95: float) -> dict[str, float | int]:
    return {
        "count": 1,
        "mean": p95,
        "p50": p95 / 2,
        "p90": p95 * 0.9,
        "p95": p95,
    }


def _write_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))
