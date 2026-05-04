from __future__ import annotations

import csv
from collections import Counter
from pathlib import Path

import orjson
import pytest

from claimbench_data.infra.services import dataset_normalizer_adapter
from claimbench_data.infra.services.csv_ground_truth_reader_adapter import find_category_csv, read_ground_truth_rows
from claimbench_core.domain.categories import (
    RAW_TO_SLUG,
    prompt_slug_for_document_class,
    slug_for_raw_category,
)
from claimbench_core.infra.config.settings import Settings
from claimbench_data.infra.services.data_application_factory import (
    build_sample_evaluation_datasets,
    default_data_application,
)


RAW_SAMPLE_A = Path("data/raw/sample-a")
RAW_SAMPLE_B = Path("data/raw/sample-b")
RAW_SAMPLE_C = Path("data/raw/sample-c")


def test_category_slug_mapping() -> None:
    assert slug_for_raw_category("ADAM_BRESSLER") == "adam_bressler"
    assert slug_for_raw_category("CMS-1450") == "cms-1450"
    assert slug_for_raw_category("CMS-1500") == "cms-1500"
    assert slug_for_raw_category("GDS") == "gds"
    assert slug_for_raw_category("MANUEL_CASTRO") == "manuel_castro"
    assert slug_for_raw_category("MISCELLANEOUS") == "miscellaneous"
    assert slug_for_raw_category("SUWANEE_FOOT_ANKLE_SPECIALISTS") == "suwanee-foot-ankle-specialist"


def test_document_class_prompt_mapping() -> None:
    assert prompt_slug_for_document_class("CMS1450/UB-04") == "cms-1450"
    assert prompt_slug_for_document_class("CMS1500") == "cms-1500"
    assert prompt_slug_for_document_class("GDS") == "gds"
    assert prompt_slug_for_document_class("ADAM_BRESSLER") == "adam_bressler"
    assert prompt_slug_for_document_class("MANUEL_CASTRO") == "manuel_castro"
    assert (
        prompt_slug_for_document_class("SUWANEE_FOOT_ANKLE_SPECIALISTS")
        == "suwanee-foot-ankle-specialist"
    )


def test_csv_parsing_across_sample_b_categories() -> None:
    expected_raw_categories = set(RAW_TO_SLUG) - {"MISCELLANEOUS"}
    assert expected_raw_categories.issubset(
        {path.name for path in RAW_SAMPLE_B.iterdir() if path.is_dir()}
    )
    total_rows = 0
    for raw_category in expected_raw_categories:
        csv_path = find_category_csv(RAW_SAMPLE_B / raw_category)
        rows = list(read_ground_truth_rows(csv_path))
        assert rows
        assert all(row.pdf_claim_id for row in rows)
        assert all(isinstance(row.ground_truth, dict) for row in rows)
        total_rows += len(rows)

    assert total_rows == 75


def test_csv_parsing_across_sample_c_categories() -> None:
    expected_raw_categories = set(RAW_TO_SLUG) - {"MISCELLANEOUS"}
    assert expected_raw_categories.issubset(
        {path.name for path in RAW_SAMPLE_C.iterdir() if path.is_dir()}
    )
    total_rows = 0
    rows_by_category = {}
    for raw_category in expected_raw_categories:
        csv_path = find_category_csv(RAW_SAMPLE_C / raw_category)
        rows = list(read_ground_truth_rows(csv_path))
        assert rows
        assert all(row.pdf_claim_id for row in rows)
        assert all(isinstance(row.ground_truth, dict) for row in rows)
        rows_by_category[raw_category] = len(rows)
        total_rows += len(rows)

    assert total_rows == 70
    assert rows_by_category["GDS"] == 3


def test_sample_a_miscellaneous_uses_document_class_prompt_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fake_render_pdf_to_pngs(pdf_path: Path, output_dir: Path, *, dpi: int, overwrite: bool = False):
        return [Path(output_dir) / "001.png"]

    monkeypatch.setattr(dataset_normalizer_adapter, "render_pdf_to_pngs", fake_render_pdf_to_pngs)

    rows = list(
        dataset_normalizer_adapter.iter_normalized_dataset_rows(
            RAW_SAMPLE_A,
            rendered_root=Path("data/processed/sample-a/rendered"),
            render_dpi=200,
        )
    )

    assert len(rows) == 60
    assert Counter(row["category"] for row in rows) == {
        "cms-1450": 15,
        "cms-1500": 15,
        "gds": 15,
        "miscellaneous": 15,
    }

    normal_rows = [row for row in rows if row["category"] != "miscellaneous"]
    assert normal_rows
    assert all(row["category"] == row["prompt_category"] for row in normal_rows)

    miscellaneous_rows = [row for row in rows if row["category"] == "miscellaneous"]
    assert miscellaneous_rows
    assert {row["prompt_category"] for row in miscellaneous_rows} == {
        "adam_bressler",
        "manuel_castro",
        "suwanee-foot-ankle-specialist",
    }
    assert all(
        row["metadata"]["category_source"] == "miscellaneous_documentClass_prompt"
        for row in miscellaneous_rows
    )


def test_named_sample_build_writes_separate_outputs(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    def fake_render_pdf_to_pngs(pdf_path: Path, output_dir: Path, *, dpi: int, overwrite: bool = False):
        return [Path(output_dir) / "001.png"]

    monkeypatch.setattr(dataset_normalizer_adapter, "render_pdf_to_pngs", fake_render_pdf_to_pngs)
    _write_minimal_sample(tmp_path, "sample-a", raw_category="MISCELLANEOUS", document_class="ADAM_BRESSLER")
    _write_minimal_sample(tmp_path, "sample-b", raw_category="CMS-1500", document_class="CMS1500")
    _write_minimal_sample(tmp_path, "sample-c", raw_category="GDS", document_class="GDS")

    results = build_sample_evaluation_datasets(
        default_data_application(),
        Settings(_env_file=None, data_root=str(tmp_path)),
    )

    assert [result.output_path for result in results] == [
        tmp_path / "processed" / "sample-a" / "dataset.jsonl",
        tmp_path / "processed" / "sample-b" / "dataset.jsonl",
        tmp_path / "processed" / "sample-c" / "dataset.jsonl",
    ]
    assert [result.rendered_image_count for result in results] == [1, 1, 1]

    sample_a_row = orjson.loads(results[0].output_path.read_bytes().splitlines()[0])
    sample_b_row = orjson.loads(results[1].output_path.read_bytes().splitlines()[0])
    sample_c_row = orjson.loads(results[2].output_path.read_bytes().splitlines()[0])
    assert sample_a_row["category"] == "miscellaneous"
    assert sample_a_row["prompt_category"] == "adam_bressler"
    assert sample_a_row["image_paths"] == [
        (tmp_path / "processed" / "sample-a" / "rendered" / "miscellaneous" / "doc1" / "001.png").as_posix()
    ]
    assert sample_b_row["category"] == "cms-1500"
    assert sample_b_row["prompt_category"] == "cms-1500"
    assert sample_b_row["image_paths"] == [
        (tmp_path / "processed" / "sample-b" / "rendered" / "cms-1500" / "doc1" / "001.png").as_posix()
    ]
    assert sample_c_row["category"] == "gds"
    assert sample_c_row["prompt_category"] == "gds"
    assert sample_c_row["image_paths"] == [
        (tmp_path / "processed" / "sample-c" / "rendered" / "gds" / "doc1" / "001.png").as_posix()
    ]


def test_missing_pdf_failure(tmp_path: Path) -> None:
    category_dir = tmp_path / "ADAM_BRESSLER"
    category_dir.mkdir()
    _write_csv(category_dir / "rows.csv", [("missing", "ADAM_BRESSLER")])

    with pytest.raises(FileNotFoundError):
        list(
            dataset_normalizer_adapter.iter_normalized_dataset_rows(
                tmp_path,
                rendered_root=tmp_path / "rendered",
                render_dpi=200,
            )
        )


def test_miscellaneous_requires_known_document_class(tmp_path: Path) -> None:
    category_dir = tmp_path / "MISCELLANEOUS"
    category_dir.mkdir()
    (category_dir / "doc1.pdf").write_bytes(b"fake")
    _write_csv(category_dir / "rows.csv", [("doc1", "UNKNOWN")])

    with pytest.raises(ValueError, match="Unknown documentClass"):
        list(
            dataset_normalizer_adapter.iter_normalized_dataset_rows(
                tmp_path,
                rendered_root=tmp_path / "rendered",
                render_dpi=200,
            )
        )


def _write_minimal_sample(
    data_root: Path,
    sample: str,
    *,
    raw_category: str,
    document_class: str,
) -> None:
    category_dir = data_root / "raw" / sample / raw_category
    category_dir.mkdir(parents=True)
    (category_dir / "doc1.pdf").write_bytes(b"fake")
    _write_csv(category_dir / "rows.csv", [("doc1", document_class)])


def _write_csv(path: Path, rows: list[tuple[str, str]]) -> None:
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["pdfClaimId", "aiResponse", "documentClass"])
        writer.writeheader()
        for pdf_claim_id, document_class in rows:
            writer.writerow(
                {
                    "pdfClaimId": pdf_claim_id,
                    "aiResponse": orjson.dumps({"patients": []}).decode("utf-8"),
                    "documentClass": document_class,
                }
            )
