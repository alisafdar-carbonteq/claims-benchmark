from __future__ import annotations

from claimbench_benchmark.application.workflow.benchmark_application_workflow import BenchmarkApplication
from claimbench_benchmark.infra.services.benchmark_provider_factory import BenchmarkProviderFactory
from claimbench_benchmark.infra.services.claim_json_response_parser_adapter import ClaimJsonResponseParser
from claimbench_benchmark.infra.services.claim_scorer_adapter import ClaimScorer
from claimbench_benchmark.infra.services.jsonl_benchmark_dataset_repository_adapter import (
    JsonlDatasetRepositoryFactory,
)
from claimbench_benchmark.infra.services.local_benchmark_run_store_adapter import LocalBenchmarkRunStore
from claimbench_core.infra.services.runtime_adapter import SystemClock
from claimbench_core.infra.services.yaml_prompt_repository_adapter import YamlPromptRepository
from claimbench_benchmark.application.workflow.benchmark_application_workflow import (
    RecomputeQualityWorkflow,
    RunBenchmarkWorkflow,
)


def default_benchmark_application() -> BenchmarkApplication:
    parser = ClaimJsonResponseParser()
    scorer = ClaimScorer()
    run_store = LocalBenchmarkRunStore()
    return BenchmarkApplication(
        run_benchmark_workflow=RunBenchmarkWorkflow(
            dataset_repository_factory=JsonlDatasetRepositoryFactory(),
            provider_factory=BenchmarkProviderFactory(),
            prompt_repository=YamlPromptRepository(),
            response_parser=parser,
            scorer=scorer,
            run_store=run_store,
            clock=SystemClock(),
        ),
        recompute_quality_workflow=RecomputeQualityWorkflow(
            response_parser=parser,
            scorer=scorer,
            run_store=run_store,
        ),
    )
