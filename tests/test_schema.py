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


def test_claim_schema_matches_original_contract_constraints() -> None:
    schema = claim_json_schema()
    definitions = schema["$defs"]

    assert schema["properties"]["vendor"]["default"] is None
    assert schema["properties"]["patients"]["items"]["$ref"] == "#/$defs/Patient"
    service = definitions["PatientService"]
    patient = definitions["Patient"]
    assert service["properties"]["cptCode"]["anyOf"][0]["pattern"] == "^[a-zA-Z0-9]{5}$"
    assert service["properties"]["cptCode"]["anyOf"][0]["minLength"] == 5
    assert service["properties"]["cptCode"]["anyOf"][0]["maxLength"] == 5
    assert service["properties"]["modifiers"]["anyOf"][0]["items"]["minLength"] == 2
    assert service["properties"]["modifiers"]["anyOf"][0]["items"]["maxLength"] == 2
    assert service["properties"]["charge"]["type"] == "number"
    assert patient["properties"]["gender"]["anyOf"][0]["enum"] == ["M", "F", "U"]
    assert "services" in patient["required"]
