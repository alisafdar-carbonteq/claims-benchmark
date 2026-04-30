from __future__ import annotations

from pathlib import Path

import pymupdf


def render_pdf_to_pngs(
    pdf_path: Path | str,
    output_dir: Path | str,
    *,
    dpi: int,
    overwrite: bool = False,
) -> list[Path]:
    pdf = Path(pdf_path)
    target_dir = Path(output_dir)
    target_dir.mkdir(parents=True, exist_ok=True)

    with pymupdf.open(pdf) as document:
        expected_paths = [target_dir / f"{page_number:03d}.png" for page_number in range(1, len(document) + 1)]

        if not overwrite and all(path.exists() for path in expected_paths):
            return expected_paths

        if overwrite:
            for path in target_dir.glob("*.png"):
                path.unlink()

        rendered_paths: list[Path] = []
        for index, page in enumerate(document, start=1):
            output_path = target_dir / f"{index:03d}.png"
            pixmap = page.get_pixmap(dpi=dpi, alpha=False)
            pixmap.save(output_path)
            rendered_paths.append(output_path)

    return rendered_paths
