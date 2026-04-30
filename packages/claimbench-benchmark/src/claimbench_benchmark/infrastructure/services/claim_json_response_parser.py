from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any

import orjson
from pydantic import ValidationError

from claimbench_benchmark.application.ports.benchmark_port import ResponseParser
from claimbench_core.domain.claim_schema import Claim


@dataclass(frozen=True)
class ParsedResponse:
    raw_text: str
    parsed_json: dict[str, Any] | None
    json_valid: bool
    schema_valid: bool
    validation_errors: list[dict[str, Any]]
    json_cleanup_applied: bool = False
    json_cleanup_reason: str | None = None


@dataclass(frozen=True)
class _RecoveredJson:
    value: Any
    reason: str


class ClaimJsonResponseParser(ResponseParser):
    def parse(self, raw_text: str) -> ParsedResponse:
        return parse_model_response(raw_text)


def parse_model_response(raw_text: str) -> ParsedResponse:
    json_valid = True
    json_cleanup_applied = False
    json_cleanup_reason: str | None = None
    try:
        value = orjson.loads(raw_text)
    except orjson.JSONDecodeError as exc:
        json_valid = False
        recovered = _recover_json_value(raw_text)
        if recovered is None:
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
        value = recovered.value
        json_cleanup_applied = True
        json_cleanup_reason = recovered.reason

    return _validate_parsed_value(
        raw_text=raw_text,
        value=value,
        json_valid=json_valid,
        json_cleanup_applied=json_cleanup_applied,
        json_cleanup_reason=json_cleanup_reason,
    )


def _validate_parsed_value(
    *,
    raw_text: str,
    value: Any,
    json_valid: bool,
    json_cleanup_applied: bool,
    json_cleanup_reason: str | None,
) -> ParsedResponse:
    if not isinstance(value, dict):
        return ParsedResponse(
            raw_text=raw_text,
            parsed_json=None,
            json_valid=json_valid,
            schema_valid=False,
            validation_errors=[
                {
                    "type": "json_type",
                    "message": "Top-level JSON response must be an object.",
                }
            ],
            json_cleanup_applied=json_cleanup_applied,
            json_cleanup_reason=json_cleanup_reason,
        )

    try:
        claim = Claim.model_validate(value)
    except ValidationError as exc:
        return ParsedResponse(
            raw_text=raw_text,
            parsed_json=value,
            json_valid=json_valid,
            schema_valid=False,
            validation_errors=exc.errors(include_url=False),
            json_cleanup_applied=json_cleanup_applied,
            json_cleanup_reason=json_cleanup_reason,
        )

    return ParsedResponse(
        raw_text=raw_text,
        parsed_json=claim.model_dump(mode="json"),
        json_valid=json_valid,
        schema_valid=True,
        validation_errors=[],
        json_cleanup_applied=json_cleanup_applied,
        json_cleanup_reason=json_cleanup_reason,
    )


def _recover_json_value(raw_text: str) -> _RecoveredJson | None:
    text = raw_text.strip()
    if not text:
        return None

    fenced_text = _strip_surrounding_markdown_fence(text)
    if fenced_text != text:
        value = _load_complete_json(fenced_text)
        if value is not None:
            return _RecoveredJson(value=value, reason="markdown_fence")

    value = _load_first_json_with_safe_tail(text)
    if value is not None:
        return _RecoveredJson(value=value, reason="trailing_markdown_fence")

    return None


def _strip_surrounding_markdown_fence(text: str) -> str:
    lines = text.splitlines()
    if not lines or not lines[0].strip().startswith("```"):
        return text

    lines = lines[1:]
    if lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _load_complete_json(text: str) -> Any | None:
    try:
        return orjson.loads(text)
    except orjson.JSONDecodeError:
        return _load_first_json_with_safe_tail(text)


def _load_first_json_with_safe_tail(text: str) -> Any | None:
    decoder = json.JSONDecoder()
    try:
        value, end_index = decoder.raw_decode(text.strip())
    except json.JSONDecodeError:
        return None

    trailing = text.strip()[end_index:]
    if trailing and not _is_safe_markdown_fence_tail(trailing):
        return None
    return value


def _is_safe_markdown_fence_tail(value: str) -> bool:
    return all(character.isspace() or character == "`" for character in value)
