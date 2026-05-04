from __future__ import annotations

from typing import Any

from claimbench_benchmark.application.ports.benchmark_port import Scorer
from claimbench_benchmark.domain.claim_scorer import QualityMetrics, score_prediction


class ClaimScorer(Scorer):
    def score(
        self,
        *,
        prediction: dict[str, Any] | None,
        ground_truth: dict[str, Any],
    ) -> QualityMetrics:
        return score_prediction(prediction=prediction, ground_truth=ground_truth)
