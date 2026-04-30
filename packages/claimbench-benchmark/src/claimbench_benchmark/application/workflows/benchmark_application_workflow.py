from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any


class BenchmarkApplication:
    def __init__(
        self,
        *,
        run_benchmark_handler: Callable[..., Path],
        recompute_quality_handler: Callable[..., Path],
    ) -> None:
        self._run_benchmark = run_benchmark_handler
        self._recompute_quality = recompute_quality_handler

    def run(
        self,
        settings: Any,
        *,
        dataset_path: Path | str | None = None,
        run_dir: Path | str | None = None,
        runs_suite: Path | str | None = None,
        limit: int | None = None,
    ) -> Path:
        return self._run_benchmark(
            settings,
            dataset_path=dataset_path,
            run_dir=run_dir,
            runs_suite=runs_suite,
            limit=limit,
        )

    def recompute_quality(
        self,
        *,
        dataset_path: Path | str,
        predictions_path: Path | str,
        output_dir: Path | str,
    ) -> Path:
        return self._recompute_quality(
            dataset_path=dataset_path,
            predictions_path=predictions_path,
            output_dir=output_dir,
        )
