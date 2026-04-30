from __future__ import annotations

from pathlib import Path

import pytest

from claimbench_benchmark.infrastructure.services.jsonl_benchmark_dataset_repository import JsonlDatasetRepository
from claimbench_benchmark.infrastructure.services.google_genai_model_client import GoogleGenAIClient
from claimbench_benchmark.infrastructure.services.openai_vllm_model_client import OpenAIVLLMClient
from claimbench_benchmark.infrastructure.services.claim_json_response_parser import ClaimJsonResponseParser
from claimbench_benchmark.infrastructure.services.vllm_server_latency_collector import (
    ClientLatencyCollector,
    VllmServerLatencyCollector,
)
from claimbench_benchmark.infrastructure.services.claim_scorer import ClaimScorer
from claimbench_benchmark.application.ports.benchmark_port import (
    BenchmarkDatasetRepository,
    InferenceProvider,
    ModelClient,
    ProviderLatencyCollector,
    ResponseParser,
    Scorer,
)
from claimbench_core.infrastructure.services.settings import Settings
from claimbench_data.infrastructure.services.data_services import (
    ClaimSchemaCanonicalizer,
    DeterministicSplitStrategy,
    FchCms1500GroundTruthExtractor,
    HuggingFaceDatasetPublisher,
    LocalJsonlDatasetWriter,
    LocalRawDatasetLocator,
    NormalizedBenchmarkDatasetReader,
    PdfDocumentRenderer,
)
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
from claimbench_report.infrastructure.services.report_services import (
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
from claimbench_review.infrastructure.services.review_services import (
    ClaimScoringService,
    JsonlDatasetSource,
    JsonReviewRecordStore,
    LocalReviewRunCatalog,
    LocalPdfAssetStore,
    LocalPromptRepository,
)
from claimbench_review.application.ports.review_port import (
    DatasetSource,
    PdfAssetStore,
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
        ReviewRecordStore,
        PdfAssetStore,
        ScoringService,
    ):
        with pytest.raises(TypeError):
            contract()


def test_data_default_adapters_implement_contracts() -> None:
    assert isinstance(LocalRawDatasetLocator(), RawDatasetLocator)
    assert isinstance(NormalizedBenchmarkDatasetReader(), RawDatasetReader)
    assert isinstance(FchCms1500GroundTruthExtractor(), GroundTruthExtractor)
    assert isinstance(ClaimSchemaCanonicalizer(), ClaimCanonicalizer)
    assert isinstance(PdfDocumentRenderer(), DocumentRenderer)
    assert isinstance(DeterministicSplitStrategy(validation_ratio=0.2, seed=3407), SplitStrategy)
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
    assert isinstance(JsonReviewRecordStore(), ReviewRecordStore)
    assert isinstance(LocalPdfAssetStore(tmp_path), PdfAssetStore)
    assert isinstance(ClaimScoringService(), ScoringService)
    assert hasattr(LocalPromptRepository(), "load_prompt")
