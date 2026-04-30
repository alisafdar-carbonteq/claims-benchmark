from __future__ import annotations

from dataclasses import dataclass

from claimbench_benchmark.infrastructure.services.google_genai_model_client import GoogleGenAIClient
from claimbench_benchmark.infrastructure.services.openai_vllm_model_client import OpenAIVLLMClient
from claimbench_benchmark.infrastructure.services.vllm_server_latency_collector import (
    ClientLatencyCollector,
    VllmServerLatencyCollector,
)
from claimbench_benchmark.application.ports.benchmark_port import InferenceProvider, ModelClient, ProviderLatencyCollector
from claimbench_core.infrastructure.services.settings import Settings


OPENAI_VLLM_BACKEND = "openai_vllm"
GOOGLE_GENAI_BACKEND = "google_genai"


@dataclass(frozen=True)
class BenchmarkProviderBundle:
    provider: InferenceProvider
    latency_collector: ProviderLatencyCollector

    def create_client(self) -> ModelClient:
        return self.provider.create_client()


class OpenAIVLLMProvider(InferenceProvider):
    name = OPENAI_VLLM_BACKEND

    def __init__(self, settings: Settings) -> None:
        settings.require_runpod()
        settings.require_vllm_metrics()
        self.settings = settings

    def create_client(self) -> ModelClient:
        return OpenAIVLLMClient(self.settings)

    def latency_collector(self) -> ProviderLatencyCollector:
        return VllmServerLatencyCollector(self.settings)


class GoogleGenAIProvider(InferenceProvider):
    name = GOOGLE_GENAI_BACKEND

    def __init__(self, settings: Settings) -> None:
        if settings.google_use_pdf_input:
            raise ValueError(
                "CLAIMBENCH_GOOGLE_USE_PDF_INPUT=true is not implemented in the shared "
                "benchmark path yet. Use false to keep Google GenAI comparable with vLLM "
                "rendered-image inputs."
            )
        settings.require_google_genai()
        self.settings = settings

    def create_client(self) -> ModelClient:
        return GoogleGenAIClient(self.settings)

    def latency_collector(self) -> ProviderLatencyCollector:
        return ClientLatencyCollector()


class BenchmarkProviderFactory:
    def create(self, settings: Settings) -> BenchmarkProviderBundle:
        backend = normalized_backend(settings)
        if backend == GOOGLE_GENAI_BACKEND:
            provider: InferenceProvider = GoogleGenAIProvider(settings)
        elif backend == OPENAI_VLLM_BACKEND:
            provider = OpenAIVLLMProvider(settings)
        else:
            raise ValueError(
                "Unsupported CLAIMBENCH_INFERENCE_BACKEND "
                f"{settings.inference_backend!r}. Expected `{OPENAI_VLLM_BACKEND}` or "
                f"`{GOOGLE_GENAI_BACKEND}`."
            )
        return BenchmarkProviderBundle(
            provider=provider,
            latency_collector=provider.latency_collector(),
        )


def normalized_backend(settings: Settings) -> str:
    return settings.inference_backend.strip().lower() or OPENAI_VLLM_BACKEND
