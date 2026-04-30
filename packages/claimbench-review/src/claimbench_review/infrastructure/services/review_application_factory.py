from __future__ import annotations

from pathlib import Path

from claimbench_review.application.workflows.review_application_workflow import ReviewApplication
from claimbench_review.infrastructure.services.review_services import (
    ClaimScoringService,
    JsonReviewRecordStore,
    JsonlDatasetSource,
    LocalPdfAssetStore,
    LocalPromptRepository,
)


def default_review_application(repo_root: Path | str = ".") -> ReviewApplication:
    root = Path(repo_root).resolve(strict=False)
    local_prompts = root / "prompts"
    return ReviewApplication(
        root,
        dataset_source=JsonlDatasetSource(),
        prompt_repository=LocalPromptRepository(local_prompts if local_prompts.is_dir() else None),
        review_record_store=JsonReviewRecordStore(),
        pdf_asset_store=LocalPdfAssetStore(root),
        scoring_service=ClaimScoringService(),
    )
