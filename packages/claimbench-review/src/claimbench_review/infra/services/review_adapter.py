from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from claimbench_core.application.ports.core_port import PromptRepository
from claimbench_core.infra.services.yaml_prompt_repository_adapter import PromptBuilder
from claimbench_core.utils.jsonl import read_jsonl
from claimbench_review.application.ports.review_port import (
    DatasetSource,
    MetricSource,
    PdfAssetStore,
    PredictionSource,
    ReviewRecordStore,
    ReviewRunCatalog,
    ScoringService,
)
from claimbench_review.domain.review_scoring import score_review_prediction


COMPLETE_RUN_FILES = frozenset(
    {
        "run_config.json",
        "predictions.jsonl",
        "sample_metrics.jsonl",
    }
)


class LocalReviewRunCatalog(ReviewRunCatalog):
    def __init__(self, runs_root: Path) -> None:
        self.runs_root = runs_root

    def list_suites(self) -> list[dict[str, Any]]:
        if not self.runs_root.is_dir():
            return []
        return [
            {"suite_id": path.name, "path": path}
            for path in sorted(candidate for candidate in self.runs_root.iterdir() if candidate.is_dir())
        ]

    def suite_dir(self, suite_id: str) -> Path:
        return self.runs_root / suite_id

    def run_dir(self, suite_dir: Path, run_id: str) -> Path:
        return suite_dir / run_id

    def complete_run_dirs(self, suite_dir: Path) -> list[Path]:
        return sorted(path for path in suite_dir.iterdir() if path.is_dir() and _is_complete_run(path))

    def run_config(self, run_dir: Path) -> dict[str, Any]:
        return _read_json(run_dir / "run_config.json")


class LocalPromptRepository(PromptRepository):
    def __init__(self, prompts_root: Path | None = None) -> None:
        self.prompt_builder = PromptBuilder(prompts_root)

    def load_prompt(self, prompt_id: str) -> str:
        return self.prompt_builder.build_prompt(prompt_id)


class JsonlDatasetSource(DatasetSource):
    def rows(self, dataset_path: Path) -> list[dict[str, Any]]:
        return list(read_jsonl(dataset_path))


class JsonlPredictionSource(PredictionSource):
    def by_sample_id(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        return {
            str(row["sample_id"]): row
            for row in read_jsonl(run_dir / "predictions.jsonl")
            if row.get("sample_id") is not None
        }


class JsonlMetricSource(MetricSource):
    def by_sample_id(self, run_dir: Path) -> dict[str, dict[str, Any]]:
        path = run_dir / "sample_metrics.jsonl"
        if not path.exists():
            return {}
        return {
            str(row["sample_id"]): row
            for row in read_jsonl(path)
            if row.get("sample_id") is not None
        }


class JsonReviewRecordStore(ReviewRecordStore):
    def write(self, record_path: Path, record: dict[str, Any]) -> None:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_bytes(orjson.dumps(record, option=orjson.OPT_INDENT_2))

    def latest(self, record_root: Path) -> dict[str, Any] | None:
        if not record_root.is_dir():
            return None
        records = sorted(record_root.glob("*/record.json"))
        if not records:
            return None
        latest = records[-1]
        return {
            "record_path": latest,
            "record": _read_json(latest),
        }


class LocalPdfAssetStore(PdfAssetStore):
    def __init__(self, repo_root: Path) -> None:
        self.repo_root = repo_root

    def resolve(self, value: str | None) -> Path | None:
        if not value:
            return None
        path = Path(value)
        candidate = path if path.is_absolute() else self.repo_root / path
        resolved = candidate.resolve(strict=False)
        try:
            resolved.relative_to(self.repo_root.resolve(strict=False))
        except ValueError:
            return None
        if resolved.suffix.lower() != ".pdf":
            return None
        return resolved


class ClaimScoringService(ScoringService):
    def score(
        self,
        *,
        prediction: dict[str, Any] | None,
        ground_truth: dict[str, Any],
    ) -> dict[str, Any]:
        return score_review_prediction(
            prediction=prediction,
            ground_truth=ground_truth,
        )


def _is_complete_run(run_dir: Path) -> bool:
    return all((run_dir / filename).exists() for filename in COMPLETE_RUN_FILES)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = orjson.loads(path.read_bytes())
    except (FileNotFoundError, orjson.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}
