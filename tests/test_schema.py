from __future__ import annotations

import pytest
from pydantic import ValidationError

from claimbench_core.domain.claim_schema import Claim, claim_json_schema


def test_claim_schema_accepts_minimal_claim() -> None:
    claim = Claim.model_validate({"patients": [{"services": [{"cptCode": "99232", "charge": 23800}]}]})

    assert claim.patients[0].services[0].cptCode == "99232"
    assert claim.model_dump(mode="json")["patients"][0]["services"][0]["charge"] == 23800


def test_claim_schema_ignores_extra_fields_like_plain_zod_object() -> None:
    claim = Claim.model_validate({"unknown": "field", "patients": []})

    assert claim.model_dump(mode="json") == {
        "vendor": None,
        "facility": None,
        "invoiceNumber": None,
        "taxId": None,
        "patients": [],
    }


def test_claim_schema_rejects_invalid_cpt_required_fields_and_empty_strings() -> None:
    with pytest.raises(ValidationError):
        Claim.model_validate({"patients": [{"services": [{"cptCode": "5767.00", "charge": 100}]}]})

    with pytest.raises(ValidationError):
        Claim.model_validate({"patients": [{"services": [{"cptCode": "99232"}]}]})

    with pytest.raises(ValidationError):
        Claim.model_validate({"patients": [{"firstName": "", "services": [{"charge": 100}]}]})

    with pytest.raises(ValidationError):
        Claim.model_validate({"vendor": "A"})

    with pytest.raises(ValidationError):
        Claim.model_validate({"patients": [{"firstName": "Jane"}]})


def test_claim_json_schema_is_available() -> None:
    schema = claim_json_schema()

    assert schema["title"] == "Claim"
    assert "patients" in schema["properties"]
    assert "patients" in schema["required"]
