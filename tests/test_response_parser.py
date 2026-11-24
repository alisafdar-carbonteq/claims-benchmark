from __future__ import annotations

import json

from claimbench.adapters.inference.response_parser import parse_model_response


VALID_CLAIM = {
    "vendor": None,
    "facility": None,
    "invoiceNumber": None,
    "taxId": None,
    "patients": [
        {
            "firstName": None,
            "lastName": None,
            "middleName": None,
            "hospitalAdmitDate": None,
            "hospitalReleaseDate": None,
            "dob": None,
            "physician": None,
            "gender": None,
            "services": [
                {
                    "dos": None,
                    "cptCode": None,
                    "modifiers": None,
                    "charge": 100,
                }
            ],
        }
    ],
}
VALID_CLAIM_TEXT = json.dumps({"patients": [{"services": [{"charge": 100}]}]})


def test_response_parser_recovers_markdown_fenced_json_but_keeps_raw_json_invalid() -> None:
    parsed = parse_model_response(f"```json\n{VALID_CLAIM_TEXT}\n```")

    assert parsed.json_valid is False
    assert parsed.schema_valid is True
    assert parsed.json_cleanup_applied is True
    assert parsed.json_cleanup_reason == "markdown_fence"
    assert parsed.parsed_json == VALID_CLAIM


def test_response_parser_recovers_json_with_trailing_markdown_fence() -> None:
    parsed = parse_model_response(f"{VALID_CLAIM_TEXT}\n```")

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
    parsed = parse_model_response(VALID_CLAIM_TEXT)

    assert parsed.json_valid is True
    assert parsed.schema_valid is True
    assert parsed.json_cleanup_applied is False
    assert parsed.parsed_json == VALID_CLAIM
