from __future__ import annotations

from pathlib import Path


SAMPLE_NAMES = ("sample-a", "sample-b", "sample-c")
DEFAULT_SAMPLE_NAME = "sample-b"


def require_sample_name(sample: str) -> str:
    normalized = sample.strip().lower()
    if normalized not in SAMPLE_NAMES:
        known = ", ".join(SAMPLE_NAMES)
        raise ValueError(f"Unknown sample {sample!r}. Known samples: {known}")
    return normalized


def sample_raw_root(data_root: str | Path, sample: str) -> Path:
    return Path(data_root) / "raw" / require_sample_name(sample)


def sample_dataset_path(data_root: str | Path, sample: str) -> Path:
    return Path(data_root) / "processed" / require_sample_name(sample) / "dataset.jsonl"


def sample_rendered_root(data_root: str | Path, sample: str) -> Path:
    return Path(data_root) / "processed" / require_sample_name(sample) / "rendered"


def resolve_benchmark_dataset_path(
    data_root: str | Path,
    dataset_path: Path | None,
    sample: str | None,
) -> Path:
    if dataset_path is not None and sample is not None:
        raise ValueError("--sample cannot be used together with --dataset-path")
    if dataset_path is not None:
        return dataset_path
    return sample_dataset_path(data_root, sample or DEFAULT_SAMPLE_NAME)
