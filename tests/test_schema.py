from __future__ import annotations

import pytest
from pydantic import ValidationError

from claimbench.schemas.claim import Claim, claim_json_schema


def test_claim_schema_accepts_minimal_claim() -> None:
    claim = Claim.model_validate({"patients": [{"services": [{"cptCode": "99232", "charge": 23800}]}]})

    assert claim.patients[0].services[0].cptCode == "99232"
    assert claim.model_dump(mode="json")["patients"][0]["services"][0]["charge"] == 23800


def test_claim_schema_ignores_extra_fields_like_plain_zod_object() -> None:
    claim = Claim.model_validate({"unknown": "field", "patients": [{"services": [{"charge": 100}]}]})

    assert claim.model_dump(mode="json") == {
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

    with pytest.raises(ValidationError):
        Claim.model_validate({"patients": []})


def test_claim_schema_caps_unbounded_arrays() -> None:
    with pytest.raises(ValidationError):
        Claim.model_validate(
            {
                "patients": [
                    {
                        "services": [
                            {
                                "charge": 100,
                                "modifiers": ["LT", "RT", "25", "59", "XS"],
                            }
                        ]
                    }
                ]
            }
        )

    with pytest.raises(ValidationError):
        Claim.model_validate(
            {
                "patients": [
                    {
                        "services": [
                            {"charge": service_index}
                            for service_index in range(65)
                        ]
                    }
                ]
            }
        )


def test_claim_json_schema_is_available() -> None:
    schema = claim_json_schema()

    assert schema["title"] == "Claim"
    assert "patients" in schema["properties"]
    assert "patients" in schema["required"]
    assert schema["properties"]["patients"]["minItems"] == 1
    assert "maxItems" not in schema["properties"]["patients"]
    assert schema["$defs"]["Patient"]["properties"]["services"]["maxItems"] == 64
    assert (
        schema["$defs"]["PatientService"]["properties"]["modifiers"]["anyOf"][0]["maxItems"]
        == 4
    )
