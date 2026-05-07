from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from uuid import uuid4

import orjson

from claimbench_core.application.ports.core_port import Clock, IdGenerator, RunRepository


class SystemClock(Clock):
    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class UuidIdGenerator(IdGenerator):
    def new_id(self, prefix: str = "") -> str:
        value = uuid4().hex
        return f"{prefix}{value}" if prefix else value


class LocalRunRepository(RunRepository):
    def write_manifest(self, path: Path, manifest: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = manifest.model_dump(mode="json") if hasattr(manifest, "model_dump") else manifest
        path.write_bytes(orjson.dumps(payload, option=orjson.OPT_INDENT_2))
