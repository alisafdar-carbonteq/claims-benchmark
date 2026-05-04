from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import re
from typing import Any

import orjson
from pydantic import ValidationError

from claimbench_core.application.ports.core_port import PromptRepository
from claimbench_core.domain.claim_schema import Claim
from claimbench_core.utils.jsonl import read_jsonl
from claimbench_review.application.ports.review_port import DatasetSource, PdfAssetStore, ReviewRecordStore, ScoringService


COMPLETE_RUN_FILES = frozenset(
    {
        "run_config.json",
        "predictions.jsonl",
        "sample_metrics.jsonl",
    }
)
REVIEW_ROOT_NAME = ".claimbench-review"


class ReviewAppError(Exception):
    def __init__(self, message: str, *, status_code: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status_code = status_code


@dataclass(frozen=True)
class RunContext:
    suite_id: str
    suite_dir: Path
    run_id: str
    run_dir: Path
    run_config: dict[str, Any]
    dataset_path: Path


class ReviewApplicationWorkflow:
    def __init__(
        self,
        repo_root: Path | str = ".",
        *,
        dataset_source: DatasetSource,
        prompt_repository: PromptRepository,
        review_record_store: ReviewRecordStore,
        pdf_asset_store: PdfAssetStore,
        scoring_service: ScoringService,
    ) -> None:
        self.repo_root = Path(repo_root).resolve(strict=False)
        self.runs_root = (self.repo_root / "data" / "runs").resolve(strict=False)
        self.review_root = (self.repo_root / REVIEW_ROOT_NAME).resolve(strict=False)
        self.dataset_source = dataset_source
        self.prompt_repository = prompt_repository
        self.review_record_store = review_record_store
        self.pdf_asset_store = pdf_asset_store
        self.scoring_service = scoring_service

    def list_suites(self) -> list[dict[str, Any]]:
        if not self.runs_root.is_dir():
            return []
        rows: list[dict[str, Any]] = []
        for suite_dir in sorted(path for path in self.runs_root.iterdir() if path.is_dir()):
            run_count = len(self._run_dirs(suite_dir))
            if not run_count:
                continue
            rows.append(
                {
                    "suite_id": suite_dir.name,
                    "name": suite_dir.name,
                    "path": _relative_path(suite_dir, self.repo_root),
                    "run_count": run_count,
                }
            )
        return rows

    def list_runs(self, suite_id: str) -> list[dict[str, Any]]:
        suite_dir = self._suite_dir(suite_id)
        rows: list[dict[str, Any]] = []
        for run_dir in self._run_dirs(suite_dir):
            config = _read_json(run_dir / "run_config.json")
            rows.append(
                {
                    "run_id": run_dir.name,
                    "label": _variant_label(config),
                    "model_name": config.get("model_name"),
                    "backend": config.get("inference_backend"),
                    "dataset": config.get("dataset"),
                    "dataset_path": config.get("dataset_path"),
                    "started_at": config.get("started_at"),
                    "variant_flags": _variant_flags(config),
                }
            )
        return rows

    def list_categories(self, suite_id: str, run_id: str) -> list[dict[str, Any]]:
        context = self._run_context(suite_id, run_id)
        counts: dict[str, int] = {}
        for sample in self._dataset_rows(context):
            category = str(sample.get("category") or "")
            if category:
                counts[category] = counts.get(category, 0) + 1
        return [
            {
                "category": category,
                "document_count": count,
            }
            for category, count in sorted(counts.items())
        ]

    def list_documents(
        self,
        suite_id: str,
        run_id: str,
        *,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        context = self._run_context(suite_id, run_id)
        predictions = self._predictions_by_sample(context)
        metrics = self._sample_metrics_by_sample(context)
        rows: list[dict[str, Any]] = []
        for index, sample in enumerate(self._dataset_rows(context)):
            sample_category = str(sample.get("category") or "")
            if category and sample_category != category:
                continue
            sample_id = str(sample["sample_id"])
            prediction = predictions.get(sample_id, {})
            metric = metrics.get(sample_id, {})
            source_pdf_path = _source_pdf_path(sample)
            rows.append(
                {
                    "index": index,
                    "sample_id": sample_id,
                    "pdfClaimId": sample.get("pdfClaimId"),
                    "category": sample_category,
                    "prompt_category": sample.get("prompt_category") or sample_category,
                    "schema_valid": prediction.get("schema_valid"),
                    "json_valid": prediction.get("json_valid"),
                    "key_f1": metric.get("key_f1"),
                    "value_similarity_score": metric.get("value_similarity_score"),
                    "null_specificity": metric.get("null_specificity"),
                    "source_pdf_path": source_pdf_path,
                    "has_pdf": self._safe_pdf_path(source_pdf_path) is not None,
                }
            )
        return rows

    def document_detail(self, suite_id: str, run_id: str, sample_id: str) -> dict[str, Any]:
        context = self._run_context(suite_id, run_id)
        sample = self._sample_by_id(context, sample_id)
        prediction = self._predictions_by_sample(context).get(sample_id, {})
        metrics = self._sample_metrics_by_sample(context).get(sample_id, {})
        sample_category = str(sample.get("category") or "")
        prompt_category = str(sample.get("prompt_category") or sample_category)
        prompt = self._prompt_for(prompt_category, context.run_config)
        source_pdf_path = _source_pdf_path(sample)
        latest_review = self._latest_review_record(context, sample_category, sample_id)

        return {
            "suite": {
                "suite_id": context.suite_id,
                "path": _relative_path(context.suite_dir, self.repo_root),
            },
            "run": {
                "run_id": context.run_id,
                "label": _variant_label(context.run_config),
                "config": context.run_config,
                "variant_flags": _variant_flags(context.run_config),
            },
            "document": {
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "category": sample_category,
                "prompt_category": prompt_category,
                "dataset_path": _relative_path(context.dataset_path, self.repo_root),
                "source_pdf_path": source_pdf_path,
                "pdf_available": self._safe_pdf_path(source_pdf_path) is not None,
                "metadata": sample.get("metadata", {}),
            },
            "prompt": {
                "source": "recomputed",
                "base_prompt": prompt,
            },
            "prediction": {
                "json_valid": prediction.get("json_valid"),
                "schema_valid": prediction.get("schema_valid"),
                "raw_text": prediction.get("raw_text"),
                "parsed_json": prediction.get("parsed_json"),
                "validation_errors": prediction.get("validation_errors", []),
            },
            "ground_truth": sample.get("ground_truth"),
            "metrics": metrics,
            "latest_review_record": latest_review,
        }

    def pdf_path(self, suite_id: str, run_id: str, sample_id: str) -> Path:
        context = self._run_context(suite_id, run_id)
        sample = self._sample_by_id(context, sample_id)
        source_pdf_path = _source_pdf_path(sample)
        pdf_path = self._safe_pdf_path(source_pdf_path)
        if pdf_path is None or not pdf_path.is_file():
            raise ReviewAppError("PDF unavailable for this document.", status_code=404)
        return pdf_path

    def save_review_record(
        self,
        suite_id: str,
        run_id: str,
        sample_id: str,
        *,
        edited_prompt: str,
        edited_prediction: dict[str, Any],
    ) -> dict[str, Any]:
        context = self._run_context(suite_id, run_id)
        sample = self._sample_by_id(context, sample_id)
        prediction = self._predictions_by_sample(context).get(sample_id, {})
        sample_category = str(sample.get("category") or "")
        prompt_category = str(sample.get("prompt_category") or sample_category)
        base_prompt = self._prompt_for(prompt_category, context.run_config)

        try:
            claim = Claim.model_validate(edited_prediction)
        except ValidationError as exc:
            raise ReviewAppError(
                "Edited prediction does not match the Claim schema.",
                status_code=422,
            ) from exc

        normalized_prediction = claim.model_dump(mode="json", exclude_unset=True)
        quality = self.scoring_service.score(
            prediction=normalized_prediction,
            ground_truth=sample["ground_truth"],
        )
        created_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")
        record = {
            "created_at": created_at,
            "suite": {
                "suite_id": context.suite_id,
                "path": _relative_path(context.suite_dir, self.repo_root),
            },
            "run": {
                "run_id": context.run_id,
                "model_name": context.run_config.get("model_name"),
                "backend": context.run_config.get("inference_backend"),
                "run_config_summary": _run_config_summary(context.run_config),
                "variant_flags": _variant_flags(context.run_config),
            },
            "document": {
                "dataset_path": _relative_path(context.dataset_path, self.repo_root),
                "category": sample_category,
                "prompt_category": prompt_category,
                "sample_id": sample_id,
                "pdfClaimId": sample.get("pdfClaimId"),
                "source_pdf_path": _source_pdf_path(sample),
            },
            "prompt": {
                "base_prompt": base_prompt,
                "edited_prompt": edited_prompt,
            },
            "original_prediction": {
                "sample_id": sample_id,
                "json_valid": prediction.get("json_valid"),
                "schema_valid": prediction.get("schema_valid"),
                "raw_text": prediction.get("raw_text"),
                "parsed_json": prediction.get("parsed_json"),
                "validation_errors": prediction.get("validation_errors", []),
            },
            "edited_prediction": {
                "schema_valid": True,
                "parsed_json": normalized_prediction,
                "quality_metrics": quality,
            },
        }
        record_path = self._review_record_path(
            context,
            category=sample_category,
            sample_id=sample_id,
            created_at=created_at,
        )
        self.review_record_store.write(record_path, record)
        return {
            "record_path": _relative_path(record_path, self.repo_root),
            "record": record,
        }

    def _run_context(self, suite_id: str, run_id: str) -> RunContext:
        suite_dir = self._suite_dir(suite_id)
        run_dir = self._run_dir(suite_dir, run_id)
        config = _read_json(run_dir / "run_config.json")
        raw_dataset_path = config.get("dataset_path")
        if not isinstance(raw_dataset_path, str) or not raw_dataset_path.strip():
            raise ReviewAppError("Selected run has no dataset_path in run_config.json.")
        dataset_path = self._resolve_repo_path(raw_dataset_path)
        if not dataset_path.is_file():
            raise ReviewAppError(f"Dataset does not exist: {raw_dataset_path}", status_code=404)
        return RunContext(
            suite_id=suite_id,
            suite_dir=suite_dir,
            run_id=run_id,
            run_dir=run_dir,
            run_config=config,
            dataset_path=dataset_path,
        )

    def _suite_dir(self, suite_id: str) -> Path:
        _validate_path_id(suite_id, "suite")
        suite_dir = (self.runs_root / suite_id).resolve(strict=False)
        _require_relative_to(suite_dir, self.runs_root, "Suite")
        if not suite_dir.is_dir():
            raise ReviewAppError(f"Unknown run suite: {suite_id}", status_code=404)
        return suite_dir

    def _run_dir(self, suite_dir: Path, run_id: str) -> Path:
        _validate_path_id(run_id, "run")
        run_dir = (suite_dir / run_id).resolve(strict=False)
        _require_relative_to(run_dir, suite_dir, "Run")
        if not run_dir.is_dir() or not _is_complete_run(run_dir):
            raise ReviewAppError(f"Unknown complete run: {run_id}", status_code=404)
        return run_dir

    def _resolve_repo_path(self, value: str) -> Path:
        path = Path(value)
        candidate = path if path.is_absolute() else self.repo_root / path
        resolved = candidate.resolve(strict=False)
        _require_relative_to(resolved, self.repo_root, "Path")
        return resolved

    def _safe_pdf_path(self, value: str | None) -> Path | None:
        return self.pdf_asset_store.resolve(value)

    def _dataset_rows(self, context: RunContext) -> list[dict[str, Any]]:
        return self.dataset_source.rows(context.dataset_path)

    def _sample_by_id(self, context: RunContext, sample_id: str) -> dict[str, Any]:
        for sample in self._dataset_rows(context):
            if str(sample.get("sample_id")) == sample_id:
                return sample
        raise ReviewAppError(f"Unknown document sample_id: {sample_id}", status_code=404)

    def _predictions_by_sample(self, context: RunContext) -> dict[str, dict[str, Any]]:
        return {
            str(row["sample_id"]): row
            for row in read_jsonl(context.run_dir / "predictions.jsonl")
            if row.get("sample_id") is not None
        }

    def _sample_metrics_by_sample(self, context: RunContext) -> dict[str, dict[str, Any]]:
        path = context.run_dir / "sample_metrics.jsonl"
        if not path.exists():
            return {}
        return {
            str(row["sample_id"]): row
            for row in read_jsonl(path)
            if row.get("sample_id") is not None
        }

    def _prompt_for(self, prompt_category: str, run_config: dict[str, Any]) -> str:
        prompt = self.prompt_repository.load_prompt(prompt_category)
        if _qianfan_thinking_active(run_config):
            return f"{prompt.rstrip()}<think>"
        return prompt

    def _review_record_path(
        self,
        context: RunContext,
        *,
        category: str,
        sample_id: str,
        created_at: str,
    ) -> Path:
        timestamp = re.sub(r"[^0-9A-Za-z]+", "", created_at)
        path = (
            self.review_root
            / "prompt-experiments"
            / _slug(context.suite_id)
            / _slug(context.run_id)
            / _slug(category)
            / _slug(sample_id)
            / timestamp
            / "record.json"
        ).resolve(strict=False)
        _require_relative_to(path, self.review_root, "Review record")
        return path

    def _latest_review_record(
        self,
        context: RunContext,
        category: str,
        sample_id: str,
    ) -> dict[str, Any] | None:
        directory = (
            self.review_root
            / "prompt-experiments"
            / _slug(context.suite_id)
            / _slug(context.run_id)
            / _slug(category)
            / _slug(sample_id)
        )
        if not directory.is_dir():
            return None
        records = sorted(directory.glob("*/record.json"))
        if not records:
            return None
        latest = records[-1]
        return {
            "record_path": _relative_path(latest, self.repo_root),
            "record": _read_json(latest),
        }

    @staticmethod
    def _run_dirs(suite_dir: Path) -> list[Path]:
        return sorted(path for path in suite_dir.iterdir() if path.is_dir() and _is_complete_run(path))


def _is_complete_run(run_dir: Path) -> bool:
    return all((run_dir / filename).exists() for filename in COMPLETE_RUN_FILES)


def _read_json(path: Path) -> dict[str, Any]:
    try:
        value = orjson.loads(path.read_bytes())
    except (FileNotFoundError, orjson.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def _source_pdf_path(sample: dict[str, Any]) -> str | None:
    metadata = sample.get("metadata")
    if not isinstance(metadata, dict):
        return None
    value = metadata.get("source_pdf_path")
    return value if isinstance(value, str) and value.strip() else None


def _variant_label(config: dict[str, Any]) -> str:
    model = str(config.get("model_name") or "")
    lower = model.lower()
    if "qianfan" in lower:
        return "Qianfan-OCR (thinking)" if _qianfan_thinking_active(config) else "Qianfan-OCR"
    if "gemma" in lower:
        google_label = _google_thinking_label(config)
        base = model.rsplit("/", 1)[-1] if "/" in model else model
        return f"{base} ({google_label})" if google_label else base
    if "gemini" in lower:
        google_label = _google_thinking_label(config)
        return f"{model} ({google_label})" if google_label else model
    if "glm" in lower:
        return "GLM-OCR"
    return model or "Unknown model"


def _variant_flags(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "use_vllm_json_guardrail",
        "qianfan_thinking_mode",
        "qianfan_thinking_active",
        "gemma_thinking_mode",
        "google_thinking_level",
        "google_media_resolution",
        "gemini_thinking_level",
        "gemini_media_resolution",
        "temperature",
        "max_tokens",
    )
    return {key: config.get(key) for key in keys if key in config}


def _google_thinking_label(config: dict[str, Any]) -> str:
    level = config.get("google_thinking_level") or config.get("gemini_thinking_level")
    if isinstance(level, str) and level.strip():
        normalized = level.strip().lower()
        model = str(config.get("model_name") or "").lower()
        if "gemma" in model:
            if normalized == "minimal":
                return "no thinking"
            if normalized == "high":
                return "thinking"
        return f"think {normalized}"
    if config.get("gemma_thinking_mode") is True:
        return "thinking"
    if config.get("gemma_thinking_mode") is False:
        return "no thinking"
    return ""


def _run_config_summary(config: dict[str, Any]) -> dict[str, Any]:
    keys = (
        "model_name",
        "dataset",
        "dataset_path",
        "inference_backend",
        "started_at",
        "temperature",
        "max_tokens",
    )
    summary = {key: config.get(key) for key in keys if key in config}
    summary.update(_variant_flags(config))
    return summary


def _qianfan_thinking_active(config: dict[str, Any]) -> bool:
    model = str(config.get("model_name") or "").lower()
    return bool(
        "qianfan-ocr" in model
        and (config.get("qianfan_thinking_active") or config.get("qianfan_thinking_mode"))
    )


def _validate_path_id(value: str, label: str) -> None:
    if not value or Path(value).name != value or value in {".", ".."}:
        raise ReviewAppError(f"Invalid {label} id: {value!r}", status_code=400)


def _require_relative_to(path: Path, root: Path, label: str) -> None:
    try:
        path.resolve(strict=False).relative_to(root.resolve(strict=False))
    except ValueError as exc:
        raise ReviewAppError(f"{label} must stay under {root}: {path}", status_code=400) from exc


def _relative_path(path: Path, root: Path) -> str:
    try:
        return path.resolve(strict=False).relative_to(root.resolve(strict=False)).as_posix()
    except ValueError:
        return str(path)


def _slug(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_.-]+", "-", value).strip("-") or "unknown"
