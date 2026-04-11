from __future__ import annotations

from typing import Any


Scalar = str | int | float | bool


def flatten_scalar_leaves(value: Any, *, prefix: str = "") -> dict[str, Scalar]:
    leaves: dict[str, Scalar] = {}

    if value is None:
        return leaves

    if isinstance(value, dict):
        for key, child in value.items():
            child_prefix = key if not prefix else f"{prefix}.{key}"
            leaves.update(flatten_scalar_leaves(child, prefix=child_prefix))
        return leaves

    if isinstance(value, list):
        for index, child in enumerate(value):
            child_prefix = f"{prefix}[{index}]"
            leaves.update(flatten_scalar_leaves(child, prefix=child_prefix))
        return leaves

    if isinstance(value, (str, int, float, bool)):
        if value == "":
            return leaves
        leaves[prefix] = value
        return leaves

    return leaves
