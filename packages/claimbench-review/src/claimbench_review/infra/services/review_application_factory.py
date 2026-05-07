from __future__ import annotations

from pathlib import Path

from claimbench_review.application.workflow.review_application_workflow import ReviewApplicationWorkflow
from claimbench_review.infra.services.review_adapter import (
    ClaimScoringService,
    JsonlMetricSource,
    JsonReviewRecordStore,
    JsonlDatasetSource,
    JsonlPredictionSource,
    LocalPdfAssetStore,
    LocalPromptRepository,
    LocalReviewRunCatalog,
)


def default_review_application(repo_root: Path | str = ".") -> ReviewApplicationWorkflow:
    root = Path(repo_root).resolve(strict=False)
    local_prompts = root / "prompts"
    return ReviewApplicationWorkflow(
        root,
        run_catalog=LocalReviewRunCatalog(root / "data" / "runs"),
        dataset_source=JsonlDatasetSource(),
        prediction_source=JsonlPredictionSource(),
        metric_source=JsonlMetricSource(),
        prompt_repository=LocalPromptRepository(local_prompts if local_prompts.is_dir() else None),
        review_record_store=JsonReviewRecordStore(),
        pdf_asset_store=LocalPdfAssetStore(root),
        scoring_service=ClaimScoringService(),
    )
