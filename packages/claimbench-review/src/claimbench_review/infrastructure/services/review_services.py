from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson

from claimbench_core.application.ports.core_port import PromptRepository
from claimbench_core.infrastructure.services.yaml_prompt_repository import PromptBuilder
from claimbench_core.utils.jsonl import read_jsonl
from claimbench_review.application.ports.review_port import (
    DatasetSource,
    PdfAssetStore,
    ReviewRecordStore,
    ReviewRunCatalog,
    ScoringService,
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


class LocalPromptRepository(PromptRepository):
    def __init__(self, prompts_root: Path | None = None) -> None:
        self.prompt_builder = PromptBuilder(prompts_root)

    def load_prompt(self, prompt_id: str) -> str:
        return self.prompt_builder.build_prompt(prompt_id)


class JsonlDatasetSource(DatasetSource):
    def rows(self, dataset_path: Path) -> list[dict[str, Any]]:
        return list(read_jsonl(dataset_path))


class JsonReviewRecordStore(ReviewRecordStore):
    def write(self, record_path: Path, record: dict[str, Any]) -> None:
        record_path.parent.mkdir(parents=True, exist_ok=True)
        record_path.write_bytes(orjson.dumps(record, option=orjson.OPT_INDENT_2))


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
        prediction_paths = set(_flatten_scalar_leaves(prediction or {}))
        ground_truth_paths = set(_flatten_scalar_leaves(ground_truth))
        true_positive = len(prediction_paths & ground_truth_paths)
        false_positive = len(prediction_paths - ground_truth_paths)
        false_negative = len(ground_truth_paths - prediction_paths)
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        return {
            "tp": true_positive,
            "fp": false_positive,
            "fn": false_negative,
            "key_precision": precision,
            "key_recall": recall,
            "key_f1": _safe_divide(2 * precision * recall, precision + recall),
        }


def _flatten_scalar_leaves(value: Any, *, prefix: str = "") -> dict[str, Any]:
    if value is None:
        return {}
    if isinstance(value, dict):
        leaves: dict[str, Any] = {}
        for key, child in value.items():
            child_prefix = key if not prefix else f"{prefix}.{key}"
            leaves.update(_flatten_scalar_leaves(child, prefix=child_prefix))
        return leaves
    if isinstance(value, list):
        leaves = {}
        for index, child in enumerate(value):
            leaves.update(_flatten_scalar_leaves(child, prefix=f"{prefix}[{index}]"))
        return leaves
    if isinstance(value, (str, int, float, bool)) and value != "":
        return {prefix: value}
    return {}


def _safe_divide(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.0
    return numerator / denominator
