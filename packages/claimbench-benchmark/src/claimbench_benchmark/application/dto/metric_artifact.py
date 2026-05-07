from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ParsedPredictionRecord:
    sample_id: str
    pdf_claim_id: Any
    category: Any
    prompt_category: Any
    json_valid: bool
    schema_valid: bool
    json_cleanup_applied: bool
    json_cleanup_reason: Any
    prediction: dict[str, Any] | None
    validation_errors: list[dict[str, Any]]

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "pdfClaimId": self.pdf_claim_id,
            "category": self.category,
            "prompt_category": self.prompt_category,
            "json_valid": self.json_valid,
            "schema_valid": self.schema_valid,
            "json_cleanup_applied": self.json_cleanup_applied,
            "json_cleanup_reason": self.json_cleanup_reason,
            "prediction": self.prediction,
            "validation_errors": self.validation_errors,
        }


@dataclass(frozen=True)
class SampleMetricRecord:
    base_fields: dict[str, Any]
    observability_fields: dict[str, Any] = field(default_factory=dict)
    quality_fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.base_fields,
            **self.observability_fields,
            **self.quality_fields,
        }
