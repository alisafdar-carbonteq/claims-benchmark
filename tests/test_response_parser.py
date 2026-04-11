from __future__ import annotations

from claimbench.adapters.inference.response_parser import parse_model_response


def test_response_parser_does_not_repair_markdown_json() -> None:
    parsed = parse_model_response('```json\n{"patients":[]}\n```')

    assert parsed.json_valid is False
    assert parsed.schema_valid is False
    assert parsed.parsed_json is None


def test_response_parser_validates_schema() -> None:
    parsed = parse_model_response('{"patients":[]}')

    assert parsed.json_valid is True
    assert parsed.schema_valid is True
    assert parsed.parsed_json == {
        "vendor": None,
        "facility": None,
        "invoiceNumber": None,
        "taxId": None,
        "patients": [],
    }
