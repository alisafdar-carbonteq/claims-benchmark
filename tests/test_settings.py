from __future__ import annotations

import pytest

from claimbench.config.settings import Settings
from claimbench.use_cases.run_benchmark import run_benchmark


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
