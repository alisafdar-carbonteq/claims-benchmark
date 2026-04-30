from __future__ import annotations

from claimbench_benchmark.application.workflows.benchmark_application_workflow import BenchmarkApplication
from claimbench_benchmark.infrastructure.services.recompute_quality_service import evaluate_prediction_file
from claimbench_benchmark.infrastructure.services.run_benchmark_service import run_benchmark


def default_benchmark_application() -> BenchmarkApplication:
    return BenchmarkApplication(
        run_benchmark_handler=run_benchmark,
        recompute_quality_handler=evaluate_prediction_file,
    )
