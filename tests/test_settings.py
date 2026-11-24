from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pytest

from claimbench.config.samples import resolve_benchmark_dataset_path
from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import (
    _apply_model_prompt_mode,
    _dataset_label,
    _default_run_dir,
    _latency_summary,
    _prompt_category_for_sample,
    _require_backend_settings,
    _run_config,
    run_benchmark,
)


def test_main_benchmark_requires_vllm_metrics_url(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        runpod_base_url="http://example.test/v1",
        runpod_api_key="test-key",
        vllm_metrics_url="",
        data_root=str(tmp_path),
    )

    with pytest.raises(ValueError, match="CLAIMBENCH_VLLM_METRICS_URL"):
        run_benchmark(
            settings,
            dataset_path=tmp_path / "missing-dataset.jsonl",
            run_dir=tmp_path / "run",
            limit=1,
        )


def test_google_genai_benchmark_does_not_require_vllm_metrics_url(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        inference_backend="google_genai",
        google_generative_ai_api_key="test-key",
        vllm_metrics_url="",
        data_root=str(tmp_path),
    )

    _require_backend_settings(settings, "google_genai")


def test_google_genai_backend_requires_google_settings() -> None:
    settings = Settings(_env_file=None, inference_backend="google_genai")

    with pytest.raises(ValueError, match="GOOGLE_GENERATIVE_AI_API_KEY"):
        settings.require_google_genai()


def test_google_genai_latency_summary_omits_empty_server_metrics() -> None:
    summary = _latency_summary(
        "google_genai",
        [{"server_e2e_latency_s": None}],
        [{"client_e2e_latency_s": 1.0}],
    )

    assert summary["latency_mode"] == "google_generative_ai_client_streaming"
    assert summary["client_e2e_latency_s"]["count"] == 1
    assert "server_e2e_latency_s" not in summary


def test_concurrent_benchmark_settings_defaults() -> None:
    settings = Settings(_env_file=None)

    assert settings.benchmark_concurrency == 3
    assert settings.vllm_metrics_sample_interval_seconds == 0.5


def test_vllm_latency_summary_keeps_server_metrics() -> None:
    summary = _latency_summary(
        "openai_vllm",
        [{"server_e2e_latency_s": 1.5, "server_metrics_ambiguous": False}],
        [{"client_e2e_latency_s": 2.0}],
    )

    assert summary["latency_mode"] == "openai_vllm_server_metrics"
    assert summary["server_e2e_latency_s"]["count"] == 1
    assert summary["client_e2e_latency_s"]["count"] == 1


def test_qianfan_thinking_mode_appends_think_token_only_for_qianfan() -> None:
    qianfan_settings = Settings(
        _env_file=None,
        model_name="baidu/Qianfan-OCR",
        qianfan_thinking_mode=True,
    )
    glm_settings = Settings(
        _env_file=None,
        model_name="zai-org/GLM-OCR",
        qianfan_thinking_mode=True,
    )
    disabled_settings = Settings(
        _env_file=None,
        model_name="baidu/Qianfan-OCR",
        qianfan_thinking_mode=False,
    )

    assert _apply_model_prompt_mode("extract\n\n", qianfan_settings).endswith("<think>")
    assert _apply_model_prompt_mode("extract", glm_settings) == "extract"
    assert _apply_model_prompt_mode("extract", disabled_settings) == "extract"


def test_prompt_category_prefers_explicit_prompt_category() -> None:
    assert (
        _prompt_category_for_sample(
            {
                "category": "miscellaneous",
                "prompt_category": "adam_bressler",
            }
        )
        == "adam_bressler"
    )
    assert _prompt_category_for_sample({"category": "cms-1450"}) == "cms-1450"


def test_benchmark_sample_flag_resolves_named_dataset_paths(tmp_path) -> None:
    assert resolve_benchmark_dataset_path(str(tmp_path), None, "sample-a") == (
        tmp_path / "processed" / "sample-a" / "dataset.jsonl"
    )
    assert resolve_benchmark_dataset_path(str(tmp_path), None, "sample-b") == (
        tmp_path / "processed" / "sample-b" / "dataset.jsonl"
    )
    assert resolve_benchmark_dataset_path(str(tmp_path), None, "sample-c") == (
        tmp_path / "processed" / "sample-c" / "dataset.jsonl"
    )
    assert resolve_benchmark_dataset_path(str(tmp_path), None, None) == (
        tmp_path / "processed" / "sample-b" / "dataset.jsonl"
    )


def test_benchmark_sample_flag_rejects_dataset_path_combo(tmp_path) -> None:
    with pytest.raises(ValueError, match="--sample cannot be used"):
        resolve_benchmark_dataset_path(str(tmp_path), tmp_path / "custom.jsonl", "sample-a")


def test_default_run_dir_includes_time_model_and_dataset() -> None:
    started_at = datetime(2026, 4, 14, 1, 2, 3, tzinfo=timezone.utc)

    assert _default_run_dir(
        "data",
        started_at,
        model_name="PaddlePaddle/PaddleOCR-VL-1.5",
        dataset_label="sample-a",
    ) == Path(
        "data/runs/sample-a/paddlepaddle-paddleocr-vl-1-5_sample-a_20260414_010203"
    ).resolve()


def test_default_run_dir_uses_explicit_run_suite() -> None:
    started_at = datetime(2026, 4, 14, 1, 2, 3, tzinfo=timezone.utc)

    assert _default_run_dir(
        "data",
        started_at,
        model_name="zai-org/GLM-OCR",
        dataset_label="sample-b",
        runs_suite="sample-b-prompt-v1-null-metrics",
    ) == Path(
        "data/runs/sample-b-prompt-v1-null-metrics/"
        "zai-org-glm-ocr_sample-b_20260414_010203"
    ).resolve()


def test_dataset_label_uses_named_sample_parent() -> None:
    assert _dataset_label("data/processed/sample-a/dataset.jsonl") == "sample-a"
    assert _dataset_label("data/custom/my-eval.jsonl") == "my-eval"


def test_run_config_only_includes_relevant_vllm_fields(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        model_name="PaddlePaddle/PaddleOCR-VL-1.5",
        use_vllm_json_guardrail=True,
        qianfan_thinking_mode=False,
    )

    config = _run_config(
        settings,
        backend="openai_vllm",
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_label="sample-a",
        output_dir=tmp_path / "run",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert config["use_vllm_json_guardrail"] is True
    assert "qianfan_thinking_mode" not in config
    assert "qianfan_thinking_active" not in config
    assert "google_thinking_level" not in config


def test_run_config_only_includes_active_qianfan_fields(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        model_name="baidu/Qianfan-OCR",
        qianfan_thinking_mode=True,
    )

    config = _run_config(
        settings,
        backend="openai_vllm",
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_label="sample-b",
        output_dir=tmp_path / "run",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert config["qianfan_thinking_mode"] is True
    assert config["qianfan_thinking_active"] is True
    assert "google_thinking_level" not in config


def test_run_config_only_includes_relevant_google_genai_fields(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        inference_backend="google_genai",
        model_name="gemma-4-31b-it",
        google_thinking_level="minimal",
        google_media_resolution="medium",
    )

    config = _run_config(
        settings,
        backend="google_genai",
        dataset_path=tmp_path / "dataset.jsonl",
        dataset_label="sample-a",
        output_dir=tmp_path / "run",
        started_at=datetime(2026, 1, 1, tzinfo=timezone.utc),
    )

    assert config["google_thinking_level"] == "minimal"
    assert config["google_media_resolution"] == "medium"
    assert config["google_use_pdf_input"] is False
    assert "gemini_thinking_level" not in config
    assert "use_vllm_json_guardrail" not in config
    assert "qianfan_thinking_mode" not in config
