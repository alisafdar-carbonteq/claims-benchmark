from __future__ import annotations

import csv
from collections.abc import Iterable
from pathlib import Path

import orjson
from pydantic import ValidationError

from claimbench_core.domain.claim_schema import Claim
from claimbench_data.application.ports.data_port import GroundTruthExtractor
from claimbench_data.domain.claim_canonicalization import canonicalize_claim_payload
from claimbench_data.domain.sft_dataset_rules import RawSftClaimRow, unwrap_ai_response_claim_payload


class GenericSftGroundTruthExtractor(GroundTruthExtractor):
    def iter_claim_rows(self, source: Path | str) -> Iterable[RawSftClaimRow]:
        path = Path(source)
        pdf_dir = path.parent
        with path.open("r", encoding="utf-8-sig", newline="") as file:
            reader = csv.DictReader(file)
            missing_columns = {"pdfClaimId", "aiResponse"} - set(reader.fieldnames or [])
            if missing_columns:
                names = ", ".join(sorted(missing_columns))
                raise ValueError(f"{path} is missing required column(s): {names}")

            for row_number, row in enumerate(reader, start=2):
                pdf_claim_id = (row.get("pdfClaimId") or "").strip()
                if not pdf_claim_id:
                    raise ValueError(f"{path}:{row_number} has an empty pdfClaimId")

                pdf_path = pdf_dir / f"{pdf_claim_id}.pdf"
                if not pdf_path.exists():
                    raise FileNotFoundError(f"Missing PDF for {path}:{row_number}: {pdf_path}")

                try:
                    raw_payload = orjson.loads(row.get("aiResponse") or "")
                except orjson.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{row_number} has invalid aiResponse JSON: {exc}") from exc
                if not isinstance(raw_payload, dict):
                    raise ValueError(f"{path}:{row_number} aiResponse must be a JSON object")

                claim_payload = unwrap_ai_response_claim_payload(raw_payload)
                canonical_payload, warnings = canonicalize_claim_payload(claim_payload)
                try:
                    claim = Claim.model_validate(canonical_payload)
                except ValidationError as exc:
                    raise ValueError(f"{path}:{row_number} ground truth does not match Claim: {exc}") from exc

                yield RawSftClaimRow(
                    pdf_claim_id=pdf_claim_id,
                    document_class=(row.get("documentClass") or "").strip() or None,
                    ground_truth=claim.model_dump(mode="json"),
                    canonicalization_warnings=warnings,
                    csv_path=path,
                    csv_row_number=row_number,
                    pdf_path=pdf_path,
                )
