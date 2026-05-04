from __future__ import annotations

from typing import Any


def build_dataset(
    application: Any,
    settings: Any,
    *,
    overwrite_rendered: bool = False,
) -> list[Any]:
    return application.build_sample_evaluation_datasets(
        settings,
        overwrite_rendered=overwrite_rendered,
    )
