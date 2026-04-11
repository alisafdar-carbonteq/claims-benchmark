from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator

import orjson


@dataclass(frozen=True)
class GroundTruthCsvRow:
    pdf_claim_id: str
    ground_truth: dict[str, Any]
    document_class: str | None
    row_number: int
    csv_path: Path


def find_category_csv(category_dir: Path | str) -> Path:
    directory = Path(category_dir)
    csv_paths = sorted(directory.glob("*.csv"))
    if len(csv_paths) != 1:
        found = ", ".join(path.name for path in csv_paths) or "none"
        raise ValueError(f"Expected exactly one CSV in {directory}, found {len(csv_paths)}: {found}")
    return csv_paths[0]


def read_ground_truth_rows(csv_path: Path | str) -> Iterator[GroundTruthCsvRow]:
    path = Path(csv_path)
    with path.open("r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        fieldnames = set(reader.fieldnames or [])
        missing = {"pdfClaimId", "aiResponse"} - fieldnames
        if missing:
            raise ValueError(f"{path} is missing required column(s): {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            pdf_claim_id = (row.get("pdfClaimId") or "").strip()
            if not pdf_claim_id:
                raise ValueError(f"{path}:{row_number} has an empty pdfClaimId")

            raw_response = row.get("aiResponse") or ""
            try:
                ground_truth = orjson.loads(raw_response)
            except orjson.JSONDecodeError as exc:
                raise ValueError(f"{path}:{row_number} has invalid aiResponse JSON: {exc}") from exc
            if not isinstance(ground_truth, dict):
                raise ValueError(f"{path}:{row_number} aiResponse must be a JSON object")

            document_class = (row.get("documentClass") or "").strip() or None
            yield GroundTruthCsvRow(
                pdf_claim_id=pdf_claim_id,
                ground_truth=ground_truth,
                document_class=document_class,
                row_number=row_number,
                csv_path=path,
            )
