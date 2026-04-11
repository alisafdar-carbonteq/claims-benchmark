from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import orjson
from pydantic import ValidationError

from claimbench.schemas.claim import Claim


@dataclass(frozen=True)
class ParsedResponse:
    raw_text: str
    parsed_json: dict[str, Any] | None
    json_valid: bool
    schema_valid: bool
    validation_errors: list[dict[str, Any]]


def parse_model_response(raw_text: str) -> ParsedResponse:
    try:
        value = orjson.loads(raw_text)
    except orjson.JSONDecodeError as exc:
        return ParsedResponse(
            raw_text=raw_text,
            parsed_json=None,
            json_valid=False,
            schema_valid=False,
            validation_errors=[
                {
                    "type": "json_decode",
                    "message": str(exc),
                }
            ],
        )

    if not isinstance(value, dict):
        return ParsedResponse(
            raw_text=raw_text,
            parsed_json=None,
            json_valid=True,
            schema_valid=False,
            validation_errors=[
                {
                    "type": "json_type",
                    "message": "Top-level JSON response must be an object.",
                }
            ],
        )

    try:
        claim = Claim.model_validate(value)
    except ValidationError as exc:
        return ParsedResponse(
            raw_text=raw_text,
            parsed_json=value,
            json_valid=True,
            schema_valid=False,
            validation_errors=exc.errors(include_url=False),
        )

    return ParsedResponse(
        raw_text=raw_text,
        parsed_json=claim.model_dump(mode="json"),
        json_valid=True,
        schema_valid=True,
        validation_errors=[],
    )
