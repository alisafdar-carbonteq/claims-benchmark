from __future__ import annotations

import re
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any


_SPACES_RE = re.compile(r"\s+")


def normalize_value(path: str, value: Any) -> Any:
    if value is None:
        return None
    if _is_charge_path(path):
        return _normalize_charge(value)
    if _is_date_path(path):
        return _normalize_date(value)
    if _is_gender_path(path) or _is_modifier_path(path) or _is_cpt_path(path):
        return _collapse_spaces(str(value)).upper()
    if _is_id_path(path):
        return re.sub(r"\s+", "", str(value).strip()).upper()
    if _is_name_path(path):
        return _collapse_spaces(str(value)).upper()
    return _collapse_spaces(str(value)).upper()


def _normalize_date(value: Any) -> str:
    text = str(value).strip()
    if not text:
        return text

    iso_match = re.match(r"^(\d{4})-(\d{2})-(\d{2})", text)
    if iso_match:
        return "-".join(iso_match.groups())

    slash_or_dash = re.match(r"^(\d{1,2})[/-](\d{1,2})[/-](\d{2}|\d{4})$", text)
    if slash_or_dash:
        month, day, year = slash_or_dash.groups()
        return _format_date(int(year), int(month), int(day))

    compact = re.match(r"^(\d{2})(\d{2})(\d{2}|\d{4})$", text)
    if compact:
        month, day, year = compact.groups()
        return _format_date(int(year), int(month), int(day))

    return _collapse_spaces(text).upper()


def _format_date(year: int, month: int, day: int) -> str:
    if year < 100:
        year = 2000 + year if year <= 30 else 1900 + year
    try:
        return date(year, month, day).isoformat()
    except ValueError:
        return f"{year:04d}-{month:02d}-{day:02d}"


def _normalize_charge(value: Any) -> int | str:
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        return int(round(value))

    text = str(value).strip()
    if not text:
        return text
    cleaned = text.replace(",", "").replace("$", "").strip()
    if "." in cleaned:
        try:
            return int((Decimal(cleaned) * Decimal("100")).to_integral_value())
        except InvalidOperation:
            return cleaned
    if re.fullmatch(r"-?\d+", cleaned):
        return int(cleaned)
    return cleaned


def _collapse_spaces(value: str) -> str:
    return _SPACES_RE.sub(" ", value.strip())


def _last_field(path: str) -> str:
    last = path.rsplit(".", maxsplit=1)[-1]
    return re.sub(r"\[\d+\]$", "", last)


def _is_date_path(path: str) -> bool:
    field = _last_field(path)
    return field in {"dos", "dob", "hospitalAdmitDate", "hospitalReleaseDate"}


def _is_charge_path(path: str) -> bool:
    return _last_field(path) == "charge"


def _is_gender_path(path: str) -> bool:
    return _last_field(path) == "gender"


def _is_modifier_path(path: str) -> bool:
    return ".modifiers[" in path or path.endswith(".modifiers")


def _is_cpt_path(path: str) -> bool:
    return _last_field(path) == "cptCode"


def _is_id_path(path: str) -> bool:
    return _last_field(path) in {"invoiceNumber", "taxId"}


def _is_name_path(path: str) -> bool:
    return _last_field(path) in {"firstName", "lastName", "middleName", "physician"}
