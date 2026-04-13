from __future__ import annotations

import pytest

from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import (
    _apply_model_prompt_mode,
    _latency_summary,
    _require_backend_settings,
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


def test_gemini_benchmark_does_not_require_vllm_metrics_url(tmp_path) -> None:
    settings = Settings(
        _env_file=None,
        inference_backend="google_gemini",
        google_generative_ai_api_key="test-key",
        vllm_metrics_url="",
        data_root=str(tmp_path),
    )

    _require_backend_settings(settings, "google_gemini")


def test_gemini_backend_requires_google_settings() -> None:
    settings = Settings(_env_file=None, inference_backend="google_gemini")

    with pytest.raises(ValueError, match="GOOGLE_GENERATIVE_AI_API_KEY"):
        settings.require_gemini()


def test_gemini_latency_summary_omits_empty_server_metrics() -> None:
    summary = _latency_summary(
        "google_gemini",
        [{"server_e2e_latency_s": None}],
        [{"client_e2e_latency_s": 1.0, "client_ttft_s": 0.8}],
    )

    assert summary["latency_mode"] == "google_generative_ai_client_streaming"
    assert summary["client_e2e_latency_s"]["count"] == 1
    assert "server_e2e_latency_s" not in summary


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
