from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CategoryInfo:
    raw_name: str
    slug: str
    prompt_file: str


CATEGORY_INFOS: tuple[CategoryInfo, ...] = (
    CategoryInfo("ADAM_BRESSLER", "adam_bressler", "adam_bressler.yaml"),
    CategoryInfo("CMS-1450", "cms-1450", "cms-1450.yaml"),
    CategoryInfo("CMS-1500", "cms-1500", "cms-1500.yaml"),
    CategoryInfo("GDS", "gds", "gds.yaml"),
    CategoryInfo("MANUEL_CASTRO", "manuel_castro", "manuel_castro.yaml"),
    CategoryInfo(
        "SUWANEE_FOOT_ANKLE_SPECIALISTS",
        "suwanee-foot-ankle-specialist",
        "suwanee-foot-ankle-specialist.yaml",
    ),
)

RAW_TO_SLUG = {category.raw_name: category.slug for category in CATEGORY_INFOS}
RAW_TO_SLUG["MISCELLANEOUS"] = "miscellaneous"
SLUG_TO_RAW = {category.slug: category.raw_name for category in CATEGORY_INFOS}
SLUG_TO_PROMPT_FILE = {category.slug: category.prompt_file for category in CATEGORY_INFOS}
DOCUMENT_CLASS_TO_PROMPT_SLUG = {
    **{category.raw_name: category.slug for category in CATEGORY_INFOS},
    "CMS1450/UB-04": "cms-1450",
    "CMS1450": "cms-1450",
    "UB-04": "cms-1450",
    "CMS1500": "cms-1500",
}


def slug_for_raw_category(raw_category: str) -> str:
    try:
        return RAW_TO_SLUG[raw_category]
    except KeyError as exc:
        known = ", ".join(sorted(RAW_TO_SLUG))
        raise ValueError(f"Unknown raw category {raw_category!r}. Known categories: {known}") from exc


def prompt_slug_for_document_class(document_class: str | None) -> str:
    normalized = (document_class or "").strip()
    if not normalized:
        known = ", ".join(sorted(DOCUMENT_CLASS_TO_PROMPT_SLUG))
        raise ValueError(f"Missing documentClass. Known document classes: {known}")
    try:
        return DOCUMENT_CLASS_TO_PROMPT_SLUG[normalized]
    except KeyError as exc:
        known = ", ".join(sorted(DOCUMENT_CLASS_TO_PROMPT_SLUG))
        raise ValueError(
            f"Unknown documentClass {document_class!r}. Known document classes: {known}"
        ) from exc
