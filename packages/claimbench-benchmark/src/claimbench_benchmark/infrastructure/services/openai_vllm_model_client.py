from __future__ import annotations

import base64
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from claimbench_benchmark.domain.model_client_response import ModelClientResponse
from claimbench_benchmark.application.ports.benchmark_port import ModelClient
from claimbench_core.infrastructure.services.settings import Settings
from claimbench_core.domain.claim_schema import claim_json_schema


class OpenAIVLLMClient(ModelClient):
    def __init__(self, settings: Settings) -> None:
        settings.require_runpod()
        self.settings = settings
        self.endpoint = f"{settings.runpod_base_url.rstrip('/')}/chat/completions"
        self.client = httpx.Client(timeout=settings.request_timeout_seconds)

    def close(self) -> None:
        self.client.close()

    def __enter__(self) -> OpenAIVLLMClient:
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
        image_content = [_image_content(Path(image_path)) for image_path in image_paths]
        content_order = _multimodal_content_order(self.settings)
        if content_order == "image_first":
            content: list[dict[str, Any]] = [
                *image_content,
                {"type": "text", "text": prompt},
            ]
        else:
            content = [
                {"type": "text", "text": prompt},
                *image_content,
            ]

        payload: dict[str, Any] = {
            "model": self.settings.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
        }
        guardrail_payload_mode = "none"
        if self.settings.use_vllm_json_guardrail:
            _apply_response_format_guardrail(payload)
            guardrail_payload_mode = "response_format"

        headers = {
            "Authorization": f"Bearer {self.settings.runpod_api_key}",
            "X-Request-Id": request_id,
        }

        started = time.perf_counter()
        response = self.client.post(self.endpoint, headers=headers, json=payload)
        if self.settings.use_vllm_json_guardrail and _should_retry_with_structured_outputs(response):
            payload.pop("response_format", None)
            _apply_structured_outputs_guardrail(payload)
            guardrail_payload_mode = "structured_outputs"
            response = self.client.post(self.endpoint, headers=headers, json=payload)
        elapsed_seconds = time.perf_counter() - started
        response.raise_for_status()
        response_json = response.json()
        raw_text = _extract_message_text(response_json)
        usage = response_json.get("usage") if isinstance(response_json.get("usage"), dict) else {}
        return ModelClientResponse(
            request_id=request_id,
            raw_text=raw_text,
            response_json=response_json,
            usage=usage,
            metadata={
                "endpoint": self.endpoint,
                "model": self.settings.model_name,
                "client_e2e_latency_s": elapsed_seconds,
                "image_count": len(image_paths),
                "multimodal_content_order": content_order,
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
                "use_vllm_json_guardrail": self.settings.use_vllm_json_guardrail,
                "guardrail_payload_mode": guardrail_payload_mode,
                "finish_reason": _extract_finish_reason(response_json),
            },
        )


def _png_data_uri(path: Path) -> str:
    with path.open("rb") as file:
        encoded = base64.b64encode(file.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def _image_content(path: Path) -> dict[str, Any]:
    return {
        "type": "image_url",
        "image_url": {
            "url": _png_data_uri(path),
        },
    }


def _multimodal_content_order(settings: Settings) -> str:
    value = settings.multimodal_content_order.strip().lower()
    if value in {"image_first", "text_first"}:
        return value
    raise ValueError(
        "CLAIMBENCH_MULTIMODAL_CONTENT_ORDER must be `text_first` or `image_first`"
    )


def _extract_message_text(response_json: dict[str, Any]) -> str:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return ""
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return ""
    message = first_choice.get("message")
    if not isinstance(message, dict):
        return ""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        text_parts: list[str] = []
        for part in content:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                text_parts.append(part["text"])
        return "".join(text_parts)
    return ""


def _extract_finish_reason(response_json: dict[str, Any]) -> str | None:
    choices = response_json.get("choices")
    if not isinstance(choices, list) or not choices:
        return None
    first_choice = choices[0]
    if not isinstance(first_choice, dict):
        return None
    finish_reason = first_choice.get("finish_reason")
    return finish_reason if isinstance(finish_reason, str) else None


def _apply_response_format_guardrail(payload: dict[str, Any]) -> None:
    payload["response_format"] = {
        "type": "json_schema",
        "json_schema": {
            "name": "claim",
            "schema": claim_json_schema(),
            "strict": True,
        },
    }


def _apply_structured_outputs_guardrail(payload: dict[str, Any]) -> None:
    payload["structured_outputs"] = {
        "json": claim_json_schema(),
    }


def _should_retry_with_structured_outputs(response: httpx.Response) -> bool:
    if response.status_code not in {400, 422}:
        return False
    text = response.text.lower()
    return any(
        marker in text
        for marker in (
            "response_format",
            "json_schema",
            "structured output",
            "structured_outputs",
            "guided decoding",
            "strict",
        )
    )
