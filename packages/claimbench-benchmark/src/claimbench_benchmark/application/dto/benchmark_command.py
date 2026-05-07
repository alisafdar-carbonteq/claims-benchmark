from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class BenchmarkRunSpec:
    settings: Any
    dataset_path: Path | str | None = None
    run_dir: Path | str | None = None
    runs_suite: Path | str | None = None
    limit: int | None = None


@dataclass(frozen=True)
class BenchmarkRunResult:
    output_dir: Path


@dataclass(frozen=True)
class RecomputeQualityCommand:
    dataset_path: Path
    predictions_path: Path
    output_dir: Path
