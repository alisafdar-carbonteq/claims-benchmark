from __future__ import annotations

from claimbench_benchmark.infrastructure.services.claim_json_response_parser import parse_model_response


def test_response_parser_recovers_markdown_fenced_json_but_keeps_raw_json_invalid() -> None:
    parsed = parse_model_response('```json\n{"patients":[]}\n```')

    assert parsed.json_valid is False
    assert parsed.schema_valid is True
    assert parsed.json_cleanup_applied is True
    assert parsed.json_cleanup_reason == "markdown_fence"
    assert parsed.parsed_json == {
        "vendor": None,
        "facility": None,
        "invoiceNumber": None,
        "taxId": None,
        "patients": [],
    }


def test_response_parser_recovers_json_with_trailing_markdown_fence() -> None:
    parsed = parse_model_response('{"patients":[]}\n```')

    assert parsed.json_valid is False
    assert parsed.schema_valid is True
    assert parsed.json_cleanup_applied is True
    assert parsed.json_cleanup_reason == "trailing_markdown_fence"
    assert parsed.parsed_json is not None


def test_response_parser_does_not_repair_incomplete_json() -> None:
    parsed = parse_model_response('{"patients": [')

    assert parsed.json_valid is False
    assert parsed.schema_valid is False
    assert parsed.json_cleanup_applied is False
    assert parsed.parsed_json is None


def test_response_parser_validates_schema() -> None:
    parsed = parse_model_response('{"patients":[]}')

    assert parsed.json_valid is True
    assert parsed.schema_valid is True
    assert parsed.json_cleanup_applied is False
    assert parsed.parsed_json == {
        "vendor": None,
        "facility": None,
        "invoiceNumber": None,
        "taxId": None,
        "patients": [],
    }
