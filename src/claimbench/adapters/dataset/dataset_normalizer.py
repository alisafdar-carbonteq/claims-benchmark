from __future__ import annotations

from dataclasses import dataclass
import re
from copy import deepcopy
from pathlib import Path
from typing import Any, Iterator

from pydantic import ValidationError

from claimbench.adapters.dataset.csv_ground_truth_reader import (
    find_category_csv,
    read_ground_truth_rows,
)
from claimbench.adapters.dataset.pdf_renderer import render_pdf_to_pngs
from claimbench.config.categories import prompt_slug_for_document_class, slug_for_raw_category
from claimbench.schemas.claim import Claim
from claimbench.utils.paths import relative_posix_path


@dataclass(frozen=True)
class DatasetBuildResult:
    output_path: Path
    row_count: int
    rendered_image_count: int


def iter_normalized_dataset_rows(
    raw_data_root: Path | str,
    *,
    rendered_root: Path | str,
    render_dpi: int,
    overwrite_rendered: bool = False,
) -> Iterator[dict[str, Any]]:
    root = Path(raw_data_root)
    if not root.exists():
        raise FileNotFoundError(f"Raw data root does not exist: {root}")

    rendered_base = Path(rendered_root)
    for category_dir in sorted(path for path in root.iterdir() if path.is_dir()):
        raw_category = category_dir.name
        csv_path = find_category_csv(category_dir)

        for csv_row in read_ground_truth_rows(csv_path):
            category_slug, prompt_category_slug, category_source = _resolve_row_categories(
                raw_category=raw_category,
                document_class=csv_row.document_class,
            )
            pdf_path = category_dir / f"{csv_row.pdf_claim_id}.pdf"
            if not pdf_path.exists():
                raise FileNotFoundError(
                    f"Missing PDF for {csv_path}:{csv_row.row_number}: {pdf_path}"
                )

            canonical_ground_truth, canonicalization_warnings = canonicalize_claim_payload(
                csv_row.ground_truth
            )
            try:
                claim = Claim.model_validate(canonical_ground_truth)
            except ValidationError as exc:
                raise ValueError(
                    f"Ground truth does not match Claim schema at "
                    f"{csv_path}:{csv_row.row_number}: {exc}"
                ) from exc

            image_dir = rendered_base / category_slug / csv_row.pdf_claim_id
            image_paths = render_pdf_to_pngs(
                pdf_path,
                image_dir,
                dpi=render_dpi,
                overwrite=overwrite_rendered,
            )

            yield {
                "sample_id": f"{category_slug}_{csv_row.pdf_claim_id}",
                "pdfClaimId": csv_row.pdf_claim_id,
                "category": category_slug,
                "prompt_category": prompt_category_slug,
                "image_paths": [relative_posix_path(path) for path in image_paths],
                "ground_truth": claim.model_dump(mode="json"),
                "schema_name": "claim",
                "metadata": {
                    "page_count": len(image_paths),
                    "source_pdf_path": relative_posix_path(pdf_path),
                    "raw_category": raw_category,
                    "documentClass": csv_row.document_class,
                    "category_source": category_source,
                    "csv_path": relative_posix_path(csv_path),
                    "csv_row_number": csv_row.row_number,
                    "render_dpi": render_dpi,
                    "ground_truth_canonicalization_warnings": canonicalization_warnings,
                },
            }


def build_normalized_dataset(
    raw_data_root: Path | str,
    output_path: Path | str,
    *,
    rendered_root: Path | str,
    render_dpi: int,
    overwrite_rendered: bool = False,
) -> DatasetBuildResult:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    row_count = 0
    rendered_image_count = 0

    with output.open("wb") as file:
        import orjson

        for row in iter_normalized_dataset_rows(
            raw_data_root,
            rendered_root=rendered_root,
            render_dpi=render_dpi,
            overwrite_rendered=overwrite_rendered,
        ):
            file.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
            row_count += 1
            rendered_image_count += len(row["image_paths"])

    return DatasetBuildResult(
        output_path=output,
        row_count=row_count,
        rendered_image_count=rendered_image_count,
    )


def _resolve_row_categories(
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


def canonicalize_claim_payload(payload: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    canonical = deepcopy(payload)
    warnings: list[str] = []
    patients = canonical.get("patients")
    if not isinstance(patients, list):
        return canonical, warnings

    for patient_index, patient in enumerate(patients):
        if not isinstance(patient, dict):
            continue
        services = patient.get("services")
        if not isinstance(services, list):
            continue
        for service_index, service in enumerate(services):
            if not isinstance(service, dict):
                continue
            modifiers = service.get("modifiers")
            if modifiers is None:
                continue
            if not isinstance(modifiers, list):
                warnings.append(
                    f"patients[{patient_index}].services[{service_index}].modifiers "
                    "was not a list and was set to null"
                )
                service["modifiers"] = None
                continue

            normalized_modifiers: list[str] = []
            for modifier_index, modifier in enumerate(modifiers):
                if modifier is None:
                    continue
                modifier_text = str(modifier).strip().upper()
                if len(modifier_text) == 2:
                    normalized_modifiers.append(modifier_text)
                    continue

                pieces = [piece for piece in re.split(r"[\s,;/]+", modifier_text) if piece]
                kept = [piece for piece in pieces if len(piece) == 2]
                if len(pieces) == 1 and len(pieces[0]) > 2 and len(pieces[0]) % 2 == 0:
                    kept = [
                        pieces[0][index : index + 2]
                        for index in range(0, len(pieces[0]), 2)
                    ]
                warnings.append(
                    f"patients[{patient_index}].services[{service_index}].modifiers"
                    f"[{modifier_index}] canonicalized from {modifier!r} to {kept!r}"
                )
                normalized_modifiers.extend(kept)

            service["modifiers"] = normalized_modifiers or None

    return canonical, warnings
