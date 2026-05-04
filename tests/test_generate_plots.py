from __future__ import annotations

import json
from pathlib import Path

from claimbench_report.infra.services.run_chart_renderer_adapter import generate_plots


def test_generate_plots_writes_null_safety_outputs(tmp_path: Path) -> None:
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "category_metrics.csv").write_text(
        "category,key_f1,value_similarity_score,null_hallucination_rate,null_specificity\n"
        "cms-1500,0.8,0.9,0.25,0.75\n",
        encoding="utf-8",
    )
    (run_dir / "global_metrics.json").write_text(
        json.dumps(
            {
                "overall_macro": {
                    "key_precision": 0.8,
                    "key_recall": 0.7,
                    "key_f1": 0.75,
                    "value_similarity_score": 0.9,
                    "null_hallucination_rate": 0.25,
                    "null_specificity": 0.75,
                }
            }
        ),
        encoding="utf-8",
    )

    outputs = generate_plots(run_dir)
    names = {path.name for path in outputs}

    assert "null_hallucination_by_category.png" in names
    assert "null_specificity_by_category.png" in names
    assert "null_safety_metrics.png" in names
