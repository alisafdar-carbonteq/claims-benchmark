from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any


class RunCatalog(ABC):
    @abstractmethod
    def list_runs(self, runs_dir: Path | str) -> list[Any]:
        raise NotImplementedError


class RunSelector(ABC):
    @abstractmethod
    def select(self, runs: list[Any]) -> list[Any]:
        raise NotImplementedError


class ReportDataLoader(ABC):
    @abstractmethod
    def load(self, runs_dir: Path | str) -> list[Any]:
        raise NotImplementedError


class ChartRenderer(ABC):
    @abstractmethod
    def render(self, *, runs_dir: Path | str, output_dir: Path | str, overwrite: bool = False) -> list[Path]:
        raise NotImplementedError


class ReportRenderer(ABC):
    @abstractmethod
    def render(self, *, output_dir: Path | str, **kwargs: Any) -> Path:
        raise NotImplementedError


class ReportBundleWriter(ABC):
    @abstractmethod
    def write(self, paths: list[Path]) -> list[Path]:
        raise NotImplementedError
