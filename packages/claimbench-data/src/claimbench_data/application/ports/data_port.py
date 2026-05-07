from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from pathlib import Path
from typing import Any


class RawDatasetLocator(ABC):
    @abstractmethod
    def resolve(self, raw_root: Path | str) -> Path:
        raise NotImplementedError


class RawDatasetReader(ABC):
    @abstractmethod
    def iter_rows(
        self,
        raw_root: Path | str,
        *,
        rendered_root: Path | str,
        render_dpi: int,
        overwrite_rendered: bool = False,
    ) -> Iterable[dict[str, Any]]:
        raise NotImplementedError


class GroundTruthExtractor(ABC):
    @abstractmethod
    def iter_claim_rows(self, source: Path | str) -> Iterable[Any]:
        raise NotImplementedError


class ClaimCanonicalizer(ABC):
    @abstractmethod
    def canonicalize(self, payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
        raise NotImplementedError


class DocumentRenderer(ABC):
    @abstractmethod
    def render(
        self,
        pdf_path: Path | str,
        output_dir: Path | str,
        *,
        dpi: int,
        overwrite: bool = False,
    ) -> list[Path]:
        raise NotImplementedError


class SplitStrategy(ABC):
    @abstractmethod
    def split(
        self,
        ids: Iterable[str],
        *,
        validation_ratio: float,
        seed: int,
    ) -> tuple[set[str], set[str]]:
        raise NotImplementedError


class DatasetWriter(ABC):
    @abstractmethod
    def write_jsonl(self, path: Path | str, rows: Iterable[dict[str, Any]]) -> int:
        raise NotImplementedError

    @abstractmethod
    def write_json(self, path: Path | str, value: dict[str, Any]) -> None:
        raise NotImplementedError


class DatasetPublisher(ABC):
    @abstractmethod
    def publish(
        self,
        *,
        manifest: Path | str,
        destination_uri: str,
        private: bool = True,
        max_shard_size: str = "100MB",
    ) -> dict[str, str]:
        raise NotImplementedError
