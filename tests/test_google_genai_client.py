from __future__ import annotations

from claimbench_benchmark.infrastructure.services.google_genai_model_client import (
    _build_config,
    _enum_or_string,
    _usage_to_dict,
)
from claimbench_core.infrastructure.services.settings import Settings


class FakeUsage:
    def model_dump(self) -> dict[str, int]:
        return {
            "prompt_token_count": 100,
            "candidates_token_count": 20,
            "thoughts_token_count": 30,
            "total_token_count": 150,
        }


class FakeEnum:
    MEDIUM = "enum-medium"


class FakeTypes:
    ThinkingLevel = FakeEnum


def test_google_genai_usage_maps_billable_output_tokens() -> None:
    usage = _usage_to_dict(FakeUsage())

    assert usage["prompt_tokens"] == 100
    assert usage["completion_tokens"] == 20
    assert usage["thoughts_tokens"] == 30
    assert usage["total_tokens"] == 150
    assert usage["billable_output_tokens"] == 50


def test_build_config_sets_thinking_level_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        google_generative_ai_api_key="test-key",
        google_thinking_level="high",
    )
    config = _build_config(settings)
    level = config.thinking_config.thinking_level
    level_str = getattr(level, "name", str(level))
    assert level_str.upper() == "HIGH"


def test_build_config_sets_minimal_thinking_level_from_settings() -> None:
    settings = Settings(
        _env_file=None,
        google_generative_ai_api_key="test-key",
        google_thinking_level="minimal",
    )
    config = _build_config(settings)
    level = config.thinking_config.thinking_level
    level_str = getattr(level, "name", str(level))
    assert level_str.upper() == "MINIMAL"


def test_build_config_omits_thinking_config_when_unset() -> None:
    settings = Settings(
        _env_file=None,
        google_generative_ai_api_key="test-key",
    )
    config = _build_config(settings)
    assert config.thinking_config is None


def test_google_genai_enum_helper_falls_back_to_string() -> None:
    assert _enum_or_string(
        FakeTypes,
        enum_name="ThinkingLevel",
        member_name="medium",
        fallback="MEDIUM",
    ) == "enum-medium"
    assert _enum_or_string(
        FakeTypes,
        enum_name="ThinkingLevel",
        member_name="high",
        fallback="HIGH",
    ) == "HIGH"
