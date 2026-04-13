from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelClientResponse:
    request_id: str
    raw_text: str
    response_json: dict[str, Any]
    usage: dict[str, Any]
    metadata: dict[str, Any]
