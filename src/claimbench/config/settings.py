from __future__ import annotations

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="CLAIMBENCH_",
        extra="ignore",
        populate_by_name=True,
    )

    runpod_base_url: str = ""
    runpod_api_key: str = ""
    vllm_metrics_url: str = ""
    model_name: str = "zai-org/GLM-OCR"
    inference_backend: str = "openai_vllm"

    raw_data_root: str = "data/raw/sample-b"
    data_root: str = "data"
    processed_dataset_path: str = "data/processed/sample-b/dataset.jsonl"
    runs_suite: str = ""

    render_dpi: int = 200
    request_timeout_seconds: float = 180.0
    benchmark_concurrency: int = 3
    vllm_metrics_sample_interval_seconds: float = 0.5

    use_vllm_json_guardrail: bool = False
    multimodal_content_order: str = "text_first"
    qianfan_thinking_mode: bool = False
    gemma_thinking_mode: bool = False
    temperature: float = 0.0
    max_tokens: int = 4096

    google_generative_ai_api_key: str = Field(
        default="",
        validation_alias="GOOGLE_GENERATIVE_AI_API_KEY",
    )
    google_thinking_level: str = ""
    google_media_resolution: str = "medium"
    google_use_pdf_input: bool = False
    google_input_token_rate_per_1m: float = 0.0
    google_output_token_rate_per_1m: float = 0.0

    pod_rate_per_second: float = 0.0
    storage_proration_usd: float = 0.0
    pod_gpu_sku: str = ""
    pod_region: str = ""
    pod_id: str = ""

    def require_runpod(self) -> None:
        missing = []
        if not self.runpod_base_url.strip():
            missing.append("CLAIMBENCH_RUNPOD_BASE_URL")
        if not self.runpod_api_key.strip():
            missing.append("CLAIMBENCH_RUNPOD_API_KEY")
        if missing:
            names = ", ".join(missing)
            raise ValueError(f"Missing required inference setting(s): {names}")

    def require_vllm_metrics(self) -> None:
        if not self.vllm_metrics_url.strip():
            raise ValueError(
                "Missing required benchmark setting: CLAIMBENCH_VLLM_METRICS_URL. "
                "The main benchmark requires vLLM /metrics for server-side latency attribution."
            )

    def require_google_genai(self) -> None:
        if not self.google_generative_ai_api_key.strip():
            raise ValueError(
                "Missing required Google GenAI setting: GOOGLE_GENERATIVE_AI_API_KEY"
            )


def get_settings() -> Settings:
    return Settings()
