from __future__ import annotations

from claimbench_core.domain.categories import prompt_slug_for_document_class, slug_for_raw_category


def resolve_row_categories(
    *,
    raw_category: str,
    document_class: str | None,
) -> tuple[str, str, str]:
    category_slug = slug_for_raw_category(raw_category)
    if category_slug == "miscellaneous":
        return (
            category_slug,
            prompt_slug_for_document_class(document_class),
            "miscellaneous_documentClass_prompt",
        )
    return category_slug, category_slug, "directory"
