from __future__ import annotations

from pathlib import Path
from typing import Any, Iterator

import orjson
import pandas as pd

from claimbench_benchmark.application.ports.benchmark_port import BenchmarkRunStore
from claimbench_core.utils.jsonl import append_jsonl, read_jsonl


class LocalBenchmarkRunStore(BenchmarkRunStore):
    def write_json(self, path: Path, value: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(orjson.dumps(value, option=orjson.OPT_INDENT_2))

    def append_jsonl(self, path: Path, row: dict[str, Any]) -> None:
        append_jsonl(path, row)

    def write_jsonl(self, path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(
            b"".join(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE) for row in rows)
        )

    def read_jsonl(self, path: Path | str) -> Iterator[dict[str, Any]]:
        yield from read_jsonl(path)

    def write_category_metrics(self, path: Path, rows: list[dict[str, Any]]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(path, index=False)

    def write_null_field_metrics(
        self,
        path: Path,
        rows: list[dict[str, Any]],
        *,
        columns: tuple[str, ...],
    ) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows, columns=columns).to_csv(path, index=False)
