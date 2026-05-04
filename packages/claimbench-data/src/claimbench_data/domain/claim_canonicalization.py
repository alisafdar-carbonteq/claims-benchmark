from __future__ import annotations

from copy import deepcopy
import re
from typing import Any


def canonicalize_claim_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    canonical = deepcopy(payload)
    warnings: list[str] = []
    patients = canonical.get("patients")
    if not isinstance(patients, list):
        return canonical, warnings

    for patient_index, patient in enumerate(patients):
        if not isinstance(patient, dict):
            continue
        services = patient.get("services")
        if not isinstance(services, list):
            continue
        for service_index, service in enumerate(services):
            if not isinstance(service, dict):
                continue
            modifiers = service.get("modifiers")
            if modifiers is None:
                continue
            if not isinstance(modifiers, list):
                warnings.append(
                    f"patients[{patient_index}].services[{service_index}].modifiers "
                    "was not a list and was set to null"
                )
                service["modifiers"] = None
                continue

            normalized_modifiers: list[str] = []
            for modifier_index, modifier in enumerate(modifiers):
                if modifier is None:
                    continue
                modifier_text = str(modifier).strip().upper()
                if len(modifier_text) == 2:
                    normalized_modifiers.append(modifier_text)
                    continue

                pieces = [piece for piece in re.split(r"[\s,;/]+", modifier_text) if piece]
                kept = [piece for piece in pieces if len(piece) == 2]
                if len(pieces) == 1 and len(pieces[0]) > 2 and len(pieces[0]) % 2 == 0:
                    kept = [
                        pieces[0][index : index + 2]
                        for index in range(0, len(pieces[0]), 2)
                    ]
                warnings.append(
                    f"patients[{patient_index}].services[{service_index}].modifiers"
                    f"[{modifier_index}] canonicalized from {modifier!r} to {kept!r}"
                )
                normalized_modifiers.extend(kept)

            service["modifiers"] = normalized_modifiers or None

    return canonical, warnings
