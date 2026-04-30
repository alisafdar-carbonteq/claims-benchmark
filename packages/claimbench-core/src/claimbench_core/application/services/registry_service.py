from __future__ import annotations

from collections.abc import Iterable
from typing import Generic, TypeVar


T = TypeVar("T")


class Registry(Generic[T]):
    def __init__(self) -> None:
        self._items: dict[str, T] = {}

    def register(self, name: str, item: T) -> None:
        key = name.strip()
        if not key:
            raise ValueError("Registry name cannot be empty.")
        if key in self._items:
            raise ValueError(f"Registry item already exists: {key}")
        self._items[key] = item

    def get(self, name: str) -> T:
        key = name.strip()
        try:
            return self._items[key]
        except KeyError as exc:
            known = ", ".join(sorted(self._items)) or "<empty>"
            raise KeyError(f"Unknown registry item {key!r}. Known: {known}") from exc

    def names(self) -> Iterable[str]:
        return tuple(sorted(self._items))
