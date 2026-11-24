from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, WithJsonSchema, constr


JsonNumber = Annotated[int | float, WithJsonSchema({"type": "number"})]
MAX_MODIFIERS_PER_SERVICE = 4
MAX_SERVICES_PER_PATIENT = 64


class PatientService(BaseModel):
    model_config = ConfigDict(extra="ignore")

    dos: str | None = Field(
        default=None,
        description="The Date of Service. ISO format, YYYY-MM-DD.",
    )
    cptCode: constr(min_length=5, max_length=5, pattern=r"^[a-zA-Z0-9]{5}$") | None = (
        Field(
            default=None,
            description="The Current Procedural Terminology (CPT/HCPCS) code, 5 digits.",
        )
    )
    modifiers: list[constr(min_length=2, max_length=2)] | None = Field(
        default=None,
        max_length=MAX_MODIFIERS_PER_SERVICE,
        description=(
            "The Procedure modifier that further qualifies the service provided. "
            "Modifiers appear in 4 boxes after the CPT/HCPCS code and there can be "
            "4 total modifiers each of them 2 characters long. e.g. 'LT' or '25 RT'"
        ),
    )
    charge: JsonNumber = Field(description="The charge for the service in US cents.")


class Patient(BaseModel):
    model_config = ConfigDict(extra="ignore")

    firstName: constr(min_length=1) | None = Field(
        default=None,
        description="The first name of the patient.",
    )
    lastName: constr(min_length=1) | None = Field(
        default=None,
        description="The last name of the patient.",
    )
    middleName: constr(min_length=1) | None = Field(
        default=None,
        description="The middle name of the patient.",
    )
    hospitalAdmitDate: str | None = Field(
        default=None,
        description="The date the patient was admitted to the hospital. ISO format, YYYY-MM-DD.",
    )
    hospitalReleaseDate: str | None = Field(
        default=None,
        description="The date the patient was released from the hospital. ISO format, YYYY-MM-DD.",
    )
    dob: str | None = Field(
        default=None,
        description="The date of birth of the patient. ISO format, YYYY-MM-DD.",
    )
    physician: constr(min_length=1) | None = Field(
        default=None,
        description="The name of the physician who performed the service.",
    )
    gender: Literal["M", "F", "U"] | None = Field(
        default=None,
        description="The gender of the patient.",
    )
    services: list[PatientService] = Field(
        min_length=1,
        max_length=MAX_SERVICES_PER_PATIENT,
        description="The services provided to the patient.",
    )


class Claim(BaseModel):
    model_config = ConfigDict(extra="ignore")

    vendor: str | None = Field(default=None, description="The name of the vendor.")
    facility: str | None = Field(default=None, description="The name of the facility.")
    invoiceNumber: str | None = Field(default=None, description="The invoice number.")
    taxId: str | None = Field(default=None, description="The tax ID of the patient.")
    patients: list[Patient] = Field(min_length=1, description="The patients in the claim.")


def claim_json_schema() -> dict:
    return Claim.model_json_schema()
