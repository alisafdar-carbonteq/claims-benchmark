from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from claimbench.use_cases.generate_comparison_plots import (
    comparison_frame,
    discover_complete_runs,
    generate_comparison_plots,
    select_latest_runs_by_model,
)


def test_selects_latest_complete_run_per_model_and_skips_incomplete(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(runs_dir / "20260101_000000", model_name="model-a", key_f1=0.1)
    _write_run(runs_dir / "20260102_000000", model_name="model-a", key_f1=0.9)
    _write_run(runs_dir / "20260103_000000", model_name="model-b", key_f1=0.5)
    _write_json(runs_dir / "20260104_000000" / "run_config.json", {"model_name": "model-c"})

    runs = discover_complete_runs(runs_dir)
    latest = select_latest_runs_by_model(runs)

    assert [run.run_id for run in latest] == ["20260102_000000", "20260103_000000"]
    frame = comparison_frame(latest)
    assert frame.loc[frame["model_name"] == "model-a", "key_f1"].item() == 0.9
    assert "model-c" not in set(frame["model_name"])


def test_latency_extraction_uses_backend_appropriate_fields(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    _write_run(
        runs_dir / "20260101_000000",
        model_name="zai-org/GLM-OCR",
        backend="openai_vllm",
        server_e2e_p95=10,
        server_ttft_p95=2,
        client_e2e_p95=99,
        client_ttft_p95=88,
    )
    _write_run(
        runs_dir / "20260102_000000",
        model_name="gemini-3-flash-preview",
        backend="google_gemini",
        server_e2e_p95=99,
        server_ttft_p95=88,
        client_e2e_p95=20,
        client_ttft_p95=5,
    )

    frame = comparison_frame(select_latest_runs_by_model(discover_complete_runs(runs_dir)))
    glm = frame.loc[frame["model_name"] == "zai-org/GLM-OCR"].iloc[0]
    gemini = frame.loc[frame["model_name"] == "gemini-3-flash-preview"].iloc[0]

    assert glm["e2e_latency_source"] == "server_e2e_latency_s"
    assert glm["ttft_source"] == "server_ttft_s"
    assert glm["e2e_latency_p95"] == 10
    assert glm["ttft_p95"] == 2
    assert gemini["e2e_latency_source"] == "client_e2e_latency_s"
    assert gemini["ttft_source"] == "client_ttft_s"
    assert gemini["e2e_latency_p95"] == 20
    assert gemini["ttft_p95"] == 5


def test_generate_comparison_plots_writes_expected_outputs(tmp_path: Path) -> None:
    runs_dir = tmp_path / "runs"
    output_dir = tmp_path / "comparison"
    _write_run(runs_dir / "20260101_000000", model_name="zai-org/GLM-OCR")
    _write_run(
        runs_dir / "20260102_000000",
        model_name="gemini-3-flash-preview",
        backend="google_gemini",
        client_e2e_p95=12,
        client_ttft_p95=4,
    )

    outputs = generate_comparison_plots(
        runs_dir=runs_dir,
        output_dir=output_dir,
        overwrite=False,
    )

    names = {path.name for path in outputs}
    assert "comparison_summary.csv" in names
    assert "quality_key_precision.png" in names
    assert "quality_key_recall.png" in names
    assert "quality_key_f1.png" in names
    assert "quality_value_similarity_score.png" in names
    assert "quality_global_summary.png" in names
    assert "latency_e2e_p50_p90_p95.png" in names
    assert "latency_ttft_p50_p90_p95.png" in names
    assert "cost_per_doc.png" in names
    assert (output_dir / "comparison_summary.csv").read_text().startswith("run_id,")


def _write_run(
    run_dir: Path,
    *,
    model_name: str,
    backend: str = "openai_vllm",
    key_f1: float = 0.7,
    server_e2e_p95: float = 3.0,
    server_ttft_p95: float = 1.0,
    client_e2e_p95: float = 4.0,
    client_ttft_p95: float = 2.0,
) -> None:
    _write_json(
        run_dir / "run_config.json",
        {
            "model_name": model_name,
            "inference_backend": backend,
        },
    )
    _write_json(
        run_dir / "global_metrics.json",
        {
            "overall_macro": {
                "key_precision": key_f1,
                "key_recall": key_f1,
                "key_f1": key_f1,
                "value_similarity_score": key_f1,
            }
        },
    )
    _write_json(
        run_dir / "latency_metrics.json",
        {
            "server_e2e_latency_s": _summary(server_e2e_p95),
            "server_ttft_s": _summary(server_ttft_p95),
            "client_e2e_latency_s": _summary(client_e2e_p95),
            "client_ttft_s": _summary(client_ttft_p95),
        },
    )
    _write_json(
        run_dir / "cost_metrics.json",
        {
            "cost_per_doc": 0.1,
        },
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
