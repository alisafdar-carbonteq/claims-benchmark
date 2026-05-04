from __future__ import annotations

from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from claimbench_review.application.workflow.review_application_workflow import ReviewAppError
from claimbench_review.infra.services.review_application_factory import default_review_application


class ReviewRecordRequest(BaseModel):
    edited_prompt: str
    edited_prediction: dict[str, Any]


def create_app(repo_root: Path | str = ".") -> FastAPI:
    workflow = default_review_application(repo_root)
    app = FastAPI(title="ClaimBench Prediction Review")
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://127.0.0.1:5173",
            "http://localhost:5173",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/api/suites")
    def list_suites() -> list[dict[str, Any]]:
        return workflow.list_suites()

    @app.get("/api/suites/{suite_id}/runs")
    def list_runs(suite_id: str) -> list[dict[str, Any]]:
        return _call(lambda: workflow.list_runs(suite_id))

    @app.get("/api/suites/{suite_id}/runs/{run_id}/categories")
    def list_categories(suite_id: str, run_id: str) -> list[dict[str, Any]]:
        return _call(lambda: workflow.list_categories(suite_id, run_id))

    @app.get("/api/suites/{suite_id}/runs/{run_id}/documents")
    def list_documents(
        suite_id: str,
        run_id: str,
        category: str | None = None,
    ) -> list[dict[str, Any]]:
        return _call(lambda: workflow.list_documents(suite_id, run_id, category=category))

    @app.get("/api/suites/{suite_id}/runs/{run_id}/documents/{sample_id}")
    def document_detail(suite_id: str, run_id: str, sample_id: str) -> dict[str, Any]:
        return _call(lambda: workflow.document_detail(suite_id, run_id, sample_id))

    @app.get("/api/suites/{suite_id}/runs/{run_id}/documents/{sample_id}/pdf")
    def document_pdf(suite_id: str, run_id: str, sample_id: str) -> FileResponse:
        path = _call(lambda: workflow.pdf_path(suite_id, run_id, sample_id))
        return FileResponse(
            path,
            headers={"Cache-Control": "no-store"},
            media_type="application/pdf",
            filename=path.name,
            content_disposition_type="inline",
        )

    @app.post("/api/suites/{suite_id}/runs/{run_id}/documents/{sample_id}/review-record")
    def save_review_record(
        suite_id: str,
        run_id: str,
        sample_id: str,
        payload: ReviewRecordRequest,
    ) -> dict[str, Any]:
        return _call(
            lambda: workflow.save_review_record(
                suite_id,
                run_id,
                sample_id,
                edited_prompt=payload.edited_prompt,
                edited_prediction=payload.edited_prediction,
            )
        )

    _mount_frontend(app, Path(repo_root).resolve(strict=False))
    return app


def _call(callback: Any) -> Any:
    try:
        return callback()
    except ReviewAppError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc


def _mount_frontend(app: FastAPI, repo_root: Path) -> None:
    dist_dir = repo_root / "apps" / "prediction-review" / "dist"
    index_path = dist_dir / "index.html"
    assets_dir = dist_dir / "assets"

    if assets_dir.is_dir():
        app.mount("/assets", StaticFiles(directory=assets_dir), name="assets")

    @app.get("/")
    def root() -> Any:
        if index_path.is_file():
            return FileResponse(index_path)
        return {
            "message": (
                "ClaimBench Prediction Review API is running. "
                "Run the React app with `npm run dev` in apps/prediction-review, "
                "or build it to serve it from this FastAPI app."
            )
        }

    @app.get("/{path:path}")
    def frontend_fallback(path: str) -> Any:
        if path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not found")
        if index_path.is_file():
            return FileResponse(index_path)
        raise HTTPException(status_code=404, detail="Frontend build not found")


app = create_app()
