from __future__ import annotations

import time
import uuid
from pathlib import Path
from typing import Any

from claimbench.adapters.inference.types import ModelClientResponse
from claimbench.config.settings import Settings
from claimbench.schemas.claim import claim_json_schema


class GeminiClient:
    def __init__(self, settings: Settings) -> None:
        settings.require_gemini()
        self.settings = settings
        try:
            from google import genai
        except ImportError as exc:  # pragma: no cover - exercised only without optional dep.
            raise RuntimeError(
                "Gemini backend requires the google-genai package. "
                "Run `uv lock && uv sync --group dev`."
            ) from exc

        self.client = genai.Client(api_key=settings.google_generative_ai_api_key)

    def close(self) -> None:
        close = getattr(self.client, "close", None)
        if callable(close):
            close()

    def __enter__(self) -> GeminiClient:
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
        first_text_at: float | None = None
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
            if chunk_text and first_text_at is None:
                first_text_at = time.perf_counter()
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
        client_ttft_s = None if first_text_at is None else first_text_at - started
        client_decode_s = (
            None if client_ttft_s is None else client_e2e_latency_s - client_ttft_s
        )
        visible_output_tokens = int(usage.get("completion_tokens") or 0)
        client_output_tokens_per_second = (
            None
            if client_decode_s is None or client_decode_s <= 0
            else visible_output_tokens / client_decode_s
        )

        return ModelClientResponse(
            request_id=request_id,
            raw_text=raw_text,
            response_json={"chunks": response_chunks},
            usage=usage,
            metadata={
                "endpoint": "google_generative_ai",
                "model": self.settings.model_name,
                "client_e2e_latency_s": client_e2e_latency_s,
                "client_ttft_s": client_ttft_s,
                "client_decode_s": client_decode_s,
                "client_output_tokens_per_second": client_output_tokens_per_second,
                "image_count": len(image_paths),
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
                "thinking_level": self.settings.gemini_thinking_level,
                "media_resolution": self.settings.gemini_media_resolution,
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
        "response_json_schema": claim_json_schema(),
        "thinking_config": types.ThinkingConfig(
            thinking_level=_enum_or_string(
                types,
                enum_name="ThinkingLevel",
                member_name=settings.gemini_thinking_level,
                fallback=settings.gemini_thinking_level.upper(),
            )
        ),
        "media_resolution": _enum_or_string(
            types,
            enum_name="MediaResolution",
            member_name=f"MEDIA_RESOLUTION_{settings.gemini_media_resolution}",
            fallback=f"MEDIA_RESOLUTION_{settings.gemini_media_resolution.upper()}",
        ),
    }
    try:
        return types.GenerateContentConfig(**config_kwargs)
    except TypeError:
        # Older SDK versions used response_schema for structured JSON output.
        schema = config_kwargs.pop("response_json_schema")
        config_kwargs["response_schema"] = schema
        return types.GenerateContentConfig(**config_kwargs)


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
