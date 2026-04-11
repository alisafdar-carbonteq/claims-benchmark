from __future__ import annotations

from pathlib import Path

import pytest

from claimbench.adapters.dataset import dataset_normalizer
from claimbench.adapters.dataset.csv_ground_truth_reader import find_category_csv, read_ground_truth_rows
from claimbench.config.categories import RAW_TO_SLUG, slug_for_raw_category


RAW_ROOT = Path("data/raw/Evaluation-Baseline-Dataset")


def test_category_slug_mapping() -> None:
    assert slug_for_raw_category("ADAM_BRESSLER") == "adam_bressler"
    assert slug_for_raw_category("CMS-1450") == "cms-1450"
    assert slug_for_raw_category("CMS-1500") == "cms-1500"
    assert slug_for_raw_category("GDS") == "gds"
    assert slug_for_raw_category("MANUEL_CASTRO") == "manuel_castro"
    assert slug_for_raw_category("SUWANEE_FOOT_ANKLE_SPECIALISTS") == "suwanee-foot-ankle-specialist"


def test_csv_parsing_across_all_six_categories() -> None:
    assert set(RAW_TO_SLUG).issubset({path.name for path in RAW_ROOT.iterdir() if path.is_dir()})
    total_rows = 0
    for raw_category in RAW_TO_SLUG:
        csv_path = find_category_csv(RAW_ROOT / raw_category)
        rows = list(read_ground_truth_rows(csv_path))
        assert rows
        assert all(row.pdf_claim_id for row in rows)
        assert all(isinstance(row.ground_truth, dict) for row in rows)
        total_rows += len(rows)

    assert total_rows == 45


def test_normalized_dataset_yields_45_rows_without_real_rendering(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_render_pdf_to_pngs(pdf_path: Path, output_dir: Path, *, dpi: int, overwrite: bool = False):
        return [Path(output_dir) / "001.png"]

    monkeypatch.setattr(dataset_normalizer, "render_pdf_to_pngs", fake_render_pdf_to_pngs)

    rows = list(
        dataset_normalizer.iter_normalized_dataset_rows(
            RAW_ROOT,
            rendered_root=Path("data/processed/rendered"),
            render_dpi=200,
        )
    )

    assert len(rows) == 45
    assert rows[0]["schema_name"] == "claim"
    assert rows[0]["category"] in set(RAW_TO_SLUG.values())
    assert rows[0]["metadata"]["raw_category"] in RAW_TO_SLUG


def test_missing_pdf_failure(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    category_dir = tmp_path / "ADAM_BRESSLER"
    category_dir.mkdir()
    (category_dir / "rows.csv").write_text(
        'pdfClaimId,aiResponse,documentClass\nmissing,"{""patients"":[]}",ADAM_BRESSLER\n',
        encoding="utf-8",
    )

    with pytest.raises(FileNotFoundError):
        list(
            dataset_normalizer.iter_normalized_dataset_rows(
                tmp_path,
                rendered_root=tmp_path / "rendered",
                render_dpi=200,
            )
        )
