from __future__ import annotations

import base64
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from claimbench.config.settings import Settings
from claimbench.schemas.claim import claim_json_schema


@dataclass(frozen=True)
class ModelClientResponse:
    request_id: str
    raw_text: str
    response_json: dict[str, Any]
    usage: dict[str, Any]
    metadata: dict[str, Any]


class OpenAIVLLMClient:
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
        content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
        for image_path in image_paths:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": _png_data_uri(Path(image_path)),
                    },
                }
            )

        payload: dict[str, Any] = {
            "model": self.settings.model_name,
            "messages": [{"role": "user", "content": content}],
            "temperature": self.settings.temperature,
            "max_tokens": self.settings.max_tokens,
        }
        if self.settings.use_vllm_json_guardrail:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {
                    "name": "claim",
                    "schema": claim_json_schema(),
                },
            }

        headers = {
            "Authorization": f"Bearer {self.settings.runpod_api_key}",
            "X-Request-Id": request_id,
        }

        started = time.perf_counter()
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
                "temperature": self.settings.temperature,
                "max_tokens": self.settings.max_tokens,
                "use_vllm_json_guardrail": self.settings.use_vllm_json_guardrail,
            },
        )


def _png_data_uri(path: Path) -> str:
    with path.open("rb") as file:
        encoded = base64.b64encode(file.read()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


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
