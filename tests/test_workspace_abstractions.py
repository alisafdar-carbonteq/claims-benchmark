from __future__ import annotations

from pathlib import Path

import pytest

from claimbench_benchmark.infra.services.jsonl_benchmark_dataset_repository_adapter import JsonlDatasetRepository
from claimbench_benchmark.infra.services.google_genai_model_client_adapter import GoogleGenAIClient
from claimbench_benchmark.infra.services.openai_vllm_model_client_adapter import OpenAIVLLMClient
from claimbench_benchmark.infra.services.claim_json_response_parser_adapter import ClaimJsonResponseParser
from claimbench_benchmark.infra.services.vllm_server_latency_collector_adapter import (
    ClientLatencyCollector,
    VllmServerLatencyCollector,
)
from claimbench_benchmark.infra.services.claim_scorer_adapter import ClaimScorer
from claimbench_benchmark.application.ports.benchmark_port import (
    BenchmarkDatasetRepository,
    InferenceProvider,
    ModelClient,
    ProviderLatencyCollector,
    ResponseParser,
    Scorer,
)
from claimbench_core.infra.config.settings import Settings
from claimbench_data.infra.services.data_services_adapter import (
    ClaimSchemaCanonicalizer,
    DeterministicSplitStrategy,
    HuggingFaceDatasetPublisher,
    LocalJsonlDatasetWriter,
    LocalRawDatasetLocator,
    NormalizedBenchmarkDatasetReader,
    PdfDocumentRenderer,
)
from claimbench_data.infra.services.sft_ground_truth_extractor_adapter import GenericSftGroundTruthExtractor
from claimbench_data.application.ports.data_port import (
    ClaimCanonicalizer,
    DatasetPublisher,
    DatasetWriter,
    DocumentRenderer,
    GroundTruthExtractor,
    RawDatasetLocator,
    RawDatasetReader,
    SplitStrategy,
)
from claimbench_report.infra.services.report_adapter import (
    ComparisonChartRenderer,
    LatestVariantRunSelector,
    LocalReportBundleWriter,
    LocalReportDataLoader,
    LocalRunCatalog,
)
from claimbench_report.application.ports.report_port import (
    ChartRenderer,
    ReportBundleWriter,
    ReportDataLoader,
    RunCatalog,
    RunSelector,
)
from claimbench_review.infra.services.review_adapter import (
    ClaimScoringService,
    JsonlMetricSource,
    JsonlDatasetSource,
    JsonlPredictionSource,
    JsonReviewRecordStore,
    LocalReviewRunCatalog,
    LocalPdfAssetStore,
    LocalPromptRepository,
)
from claimbench_review.application.ports.review_port import (
    DatasetSource,
    MetricSource,
    PdfAssetStore,
    PredictionSource,
    ReviewRecordStore,
    ReviewRunCatalog,
    ScoringService,
)


def test_package_owned_contracts_are_abstract() -> None:
    for contract in (
        RawDatasetLocator,
        RawDatasetReader,
        GroundTruthExtractor,
        ClaimCanonicalizer,
        DocumentRenderer,
        SplitStrategy,
        DatasetWriter,
        DatasetPublisher,
        BenchmarkDatasetRepository,
        InferenceProvider,
        ModelClient,
        ProviderLatencyCollector,
        ResponseParser,
        Scorer,
        RunCatalog,
        RunSelector,
        ReportDataLoader,
        ChartRenderer,
        ReportBundleWriter,
        ReviewRunCatalog,
        DatasetSource,
        PredictionSource,
        MetricSource,
        ReviewRecordStore,
        PdfAssetStore,
        ScoringService,
    ):
        with pytest.raises(TypeError):
            contract()


def test_data_default_adapters_implement_contracts() -> None:
    assert isinstance(LocalRawDatasetLocator(), RawDatasetLocator)
    assert isinstance(NormalizedBenchmarkDatasetReader(), RawDatasetReader)
    assert isinstance(GenericSftGroundTruthExtractor(), GroundTruthExtractor)
    assert isinstance(ClaimSchemaCanonicalizer(), ClaimCanonicalizer)
    assert isinstance(PdfDocumentRenderer(), DocumentRenderer)
    assert isinstance(DeterministicSplitStrategy(), SplitStrategy)
    assert isinstance(LocalJsonlDatasetWriter(), DatasetWriter)
    assert isinstance(HuggingFaceDatasetPublisher(), DatasetPublisher)


def test_benchmark_default_adapters_implement_contracts(tmp_path: Path) -> None:
    assert isinstance(JsonlDatasetRepository(tmp_path / "dataset.jsonl"), BenchmarkDatasetRepository)
    assert issubclass(OpenAIVLLMClient, ModelClient)
    assert issubclass(GoogleGenAIClient, ModelClient)
    assert isinstance(VllmServerLatencyCollector(Settings(_env_file=None)), ProviderLatencyCollector)
    assert isinstance(ClientLatencyCollector(), ProviderLatencyCollector)
    assert isinstance(ClaimJsonResponseParser(), ResponseParser)
    assert isinstance(ClaimScorer(), Scorer)


def test_report_default_adapters_implement_contracts() -> None:
    assert isinstance(LocalRunCatalog(), RunCatalog)
    assert isinstance(LatestVariantRunSelector(), RunSelector)
    assert isinstance(LocalReportDataLoader(), ReportDataLoader)
    assert isinstance(ComparisonChartRenderer(), ChartRenderer)
    assert isinstance(LocalReportBundleWriter(), ReportBundleWriter)


def test_review_default_adapters_implement_contracts(tmp_path: Path) -> None:
    assert isinstance(LocalReviewRunCatalog(tmp_path), ReviewRunCatalog)
    assert isinstance(JsonlDatasetSource(), DatasetSource)
    assert isinstance(JsonlPredictionSource(), PredictionSource)
    assert isinstance(JsonlMetricSource(), MetricSource)
    assert isinstance(JsonReviewRecordStore(), ReviewRecordStore)
    assert isinstance(LocalPdfAssetStore(tmp_path), PdfAssetStore)
    assert isinstance(ClaimScoringService(), ScoringService)
    assert hasattr(LocalPromptRepository(), "load_prompt")
