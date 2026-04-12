from __future__ import annotations

import pytest

from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import _apply_model_prompt_mode, run_benchmark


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
