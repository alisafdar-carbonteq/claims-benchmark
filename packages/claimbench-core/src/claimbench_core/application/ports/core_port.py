from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any


class PromptRepository(ABC):
    @abstractmethod
    def load_prompt(self, prompt_id: str) -> str:
        raise NotImplementedError


class ArtifactStore(ABC):
    @abstractmethod
    def read_bytes(self, uri: str) -> bytes:
        raise NotImplementedError

    @abstractmethod
    def write_bytes(self, uri: str, payload: bytes) -> str:
        raise NotImplementedError


class DatasetRepository(ABC):
    @abstractmethod
    def iter_rows(self, uri: str) -> Any:
        raise NotImplementedError


class RunRepository(ABC):
    @abstractmethod
    def write_manifest(self, path: Path, manifest: Any) -> None:
        raise NotImplementedError


class ObjectPublisher(ABC):
    @abstractmethod
    def publish(self, local_path: Path, destination_uri: str, **kwargs: Any) -> str:
        raise NotImplementedError


class Clock(ABC):
    @abstractmethod
    def now(self) -> datetime:
        raise NotImplementedError


class IdGenerator(ABC):
    @abstractmethod
    def new_id(self, prefix: str = "") -> str:
        raise NotImplementedError
