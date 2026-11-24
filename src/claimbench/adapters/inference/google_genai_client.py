from __future__ import annotations

from copy import deepcopy
import time
import uuid
from pathlib import Path
from typing import Any

from claimbench.adapters.inference.types import ModelClientResponse
from claimbench.config.settings import Settings
from claimbench.schemas.claim import claim_json_schema


class GoogleGenAIClient:
    def __init__(self, settings: Settings) -> None:
        settings.require_google_genai()
        self.settings = settings
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - exercised only without optional dep.
            raise RuntimeError(
                "Google GenAI backend requires the google-genai package. "
                "Run `uv lock && uv sync --group dev`."
            ) from exc

        self.client = genai.Client(api_key=settings.google_generative_ai_api_key)

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> GoogleGenAIClient:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def complete(
        self,
        *,
        prompt: str,
        image_paths: list[Path | str],
        request_id: str | None = None,
    ) -> ModelClientResponse:
        request_id = request_id or str(uuid.uuid4())
        contents = _build_contents(prompt, image_paths)
        config = _build_config(self.settings)

        started = time.perf_counter()
        text_chunks: list[str] = []
        usage: dict[str, Any] = {}
        finish_reason: str | None = None
        response_chunks: list[dict[str, Any]] = []

        stream = self.client.models.generate_content_stream(
            model=self.settings.model_name,
            contents=contents,
            config=config,
        )
        for chunk in stream:
            chunk_text = _chunk_text(chunk)
            if chunk_text:
                text_chunks.append(chunk_text)

            chunk_usage = _usage_to_dict(getattr(chunk, "usage_metadata", None))
            if chunk_usage:
                usage = chunk_usage
            finish_reason = _finish_reason(chunk) or finish_reason
            response_chunks.append(_dump_response_like(chunk))

        ended = time.perf_counter()
        raw_text = "".join(text_chunks)
        client_e2e_latency_s = ended - started

        return ModelClientResponse(
            request_id=request_id,
            raw_text=raw_text,
            response_json={"chunks": response_chunks},
            usage=usage,
            metadata={
                "endpoint": "google_generative_ai",
                "model": self.settings.model_name,
                "client_e2e_latency_s": client_e2e_latency_s,
                "image_count": len(image_paths),
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
                "thinking_level": self.settings.google_thinking_level or None,
                "media_resolution": self.settings.google_media_resolution,
                "finish_reason": finish_reason,
            },
        )


def _build_contents(prompt: str, image_paths: list[Path | str]) -> list[Any]:
    from google.genai import types

    contents: list[Any] = [prompt]
    for image_path in image_paths:
        path = Path(image_path)
        contents.append(types.Part.from_bytes(data=path.read_bytes(), mime_type="image/png"))
    return contents


def _build_config(settings: Settings) -> Any:
    from google.genai import types

    config_kwargs: dict[str, Any] = {
        "temperature": settings.temperature,
        "max_output_tokens": settings.max_tokens,
        "response_mime_type": "application/json",
        "response_json_schema": _google_claim_schema(),
    }

    thinking_config = _thinking_config(settings, types)
    if thinking_config is not None:
        config_kwargs["thinking_config"] = thinking_config

    media_resolution = settings.google_media_resolution.strip()
    if media_resolution:
        config_kwargs["media_resolution"] = _enum_or_string(
            types,
            enum_name="MediaResolution",
            member_name=f"MEDIA_RESOLUTION_{media_resolution}",
            fallback=f"MEDIA_RESOLUTION_{media_resolution.upper()}",
        )

    try:
        return types.GenerateContentConfig(**config_kwargs)
    except TypeError:
        # Older SDK versions used response_schema for structured JSON output.
        schema = config_kwargs.pop("response_json_schema")
        config_kwargs["response_schema"] = schema
        return types.GenerateContentConfig(**config_kwargs)


def _google_claim_schema() -> dict[str, Any]:
    schema = claim_json_schema()
    normalized = deepcopy(schema)
    _strip_schema_key(normalized, "maxItems")
    return normalized


def _strip_schema_key(value: Any, key: str) -> None:
    if isinstance(value, dict):
        value.pop(key, None)
        for child in value.values():
            _strip_schema_key(child, key)
        return
    if isinstance(value, list):
        for child in value:
            _strip_schema_key(child, key)


def _thinking_config(settings: Settings, types_module: Any) -> Any | None:
    thinking_level = settings.google_thinking_level.strip()
    if thinking_level:
        return types_module.ThinkingConfig(
            thinking_level=_enum_or_string(
                types_module,
                enum_name="ThinkingLevel",
                member_name=thinking_level,
                fallback=thinking_level.upper(),
            )
        )
    return None


def _enum_or_string(
    types_module: Any,
    *,
    enum_name: str,
    member_name: str,
    fallback: str,
) -> Any:
    enum = getattr(types_module, enum_name, None)
    normalized = member_name.strip().upper()
    if enum is not None and hasattr(enum, normalized):
        return getattr(enum, normalized)
    return fallback


def _chunk_text(chunk: Any) -> str:
    text = getattr(chunk, "text", "")
    return text if isinstance(text, str) else ""


def _finish_reason(response: Any) -> str | None:
    try:
        value = response.candidates[0].finish_reason
    except (AttributeError, IndexError, TypeError):
        return None
    return str(value) if value is not None else None


def _usage_to_dict(usage_metadata: Any) -> dict[str, Any]:
    if usage_metadata is None:
        return {}
    data = _dump_response_like(usage_metadata)
    prompt_tokens = _int_or_none(data.get("prompt_token_count"))
    completion_tokens = _int_or_none(data.get("candidates_token_count"))
    total_tokens = _int_or_none(data.get("total_token_count"))
    thoughts_tokens = _int_or_zero(data.get("thoughts_token_count"))
    billable_output_tokens = None
    if total_tokens is not None and prompt_tokens is not None:
        billable_output_tokens = max(total_tokens - prompt_tokens, 0)
    elif completion_tokens is not None:
        billable_output_tokens = completion_tokens + thoughts_tokens

    return {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": total_tokens,
        "thoughts_tokens": thoughts_tokens,
        "billable_output_tokens": billable_output_tokens,
        "raw_usage_metadata": data,
    }


def _int_or_none(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _int_or_zero(value: Any) -> int:
    parsed = _int_or_none(value)
    return parsed if parsed is not None else 0


def _dump_response_like(value: Any) -> dict[str, Any]:
    if isinstance(value, dict):
        return value
    for method_name in ("model_dump", "to_json_dict", "to_dict"):
        method = getattr(value, method_name, None)
        if callable(method):
            dumped = method()
            if isinstance(dumped, dict):
                return dumped
    return {}
