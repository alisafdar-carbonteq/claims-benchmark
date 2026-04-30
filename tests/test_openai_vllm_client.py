from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import httpx

import claimbench_benchmark.infrastructure.services.openai_vllm_model_client as client_module
from claimbench_benchmark.infrastructure.services.openai_vllm_model_client import OpenAIVLLMClient
from claimbench_core.infrastructure.services.settings import Settings


def fake_response(status_code: int, **kwargs: Any) -> httpx.Response:
    return httpx.Response(
        status_code,
        request=httpx.Request("POST", "http://example.test/v1/chat/completions"),
        **kwargs,
    )


class FakeHTTPClient:
    def __init__(self, responses: list[httpx.Response]) -> None:
        self.responses = responses
        self.requests: list[dict[str, Any]] = []

    def post(self, endpoint: str, *, headers: dict[str, str], json: dict[str, Any]) -> httpx.Response:
        self.requests.append({"endpoint": endpoint, "headers": headers, "json": copy.deepcopy(json)})
        return self.responses.pop(0)

    def close(self) -> None:
        return None


def test_vllm_guardrail_uses_strict_response_format(monkeypatch, tmp_path: Path) -> None:
    fake_client = FakeHTTPClient(
        [
            fake_response(
                200,
                json={
                    "choices": [{"message": {"content": '{"patients": []}'}, "finish_reason": "stop"}],
                    "usage": {},
                },
            )
        ]
    )
    monkeypatch.setattr(client_module.httpx, "Client", lambda timeout: fake_client)

    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"png")
    settings = Settings(
        _env_file=None,
        runpod_base_url="http://example.test/v1",
        runpod_api_key="test-key",
        use_vllm_json_guardrail=True,
    )

    with OpenAIVLLMClient(settings) as client:
        response = client.complete(prompt="extract", image_paths=[image_path])

    payload = fake_client.requests[0]["json"]
    assert response.metadata["guardrail_payload_mode"] == "response_format"
    assert response.metadata["finish_reason"] == "stop"
    assert payload["response_format"]["type"] == "json_schema"
    assert payload["response_format"]["json_schema"]["name"] == "claim"
    assert payload["response_format"]["json_schema"]["strict"] is True
    assert "schema" in payload["response_format"]["json_schema"]
    assert "structured_outputs" not in payload


def test_vllm_guardrail_retries_with_structured_outputs_on_response_format_rejection(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake_client = FakeHTTPClient(
        [
            fake_response(400, text="response_format json_schema is not supported"),
            fake_response(
                200,
                json={"choices": [{"message": {"content": '{"patients": []}'}}], "usage": {}},
            ),
        ]
    )
    monkeypatch.setattr(client_module.httpx, "Client", lambda timeout: fake_client)

    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"png")
    settings = Settings(
        _env_file=None,
        runpod_base_url="http://example.test/v1",
        runpod_api_key="test-key",
        use_vllm_json_guardrail=True,
    )

    with OpenAIVLLMClient(settings) as client:
        response = client.complete(prompt="extract", image_paths=[image_path])

    first_payload = fake_client.requests[0]["json"]
    second_payload = fake_client.requests[1]["json"]
    assert response.metadata["guardrail_payload_mode"] == "structured_outputs"
    assert "response_format" in first_payload
    assert "response_format" not in second_payload
    assert "structured_outputs" in second_payload
    assert "json" in second_payload["structured_outputs"]


def test_vllm_client_can_send_images_before_text(monkeypatch, tmp_path: Path) -> None:
    fake_client = FakeHTTPClient(
        [
            fake_response(
                200,
                json={"choices": [{"message": {"content": '{"patients": []}'}}], "usage": {}},
            )
        ]
    )
    monkeypatch.setattr(client_module.httpx, "Client", lambda timeout: fake_client)

    image_path = tmp_path / "page.png"
    image_path.write_bytes(b"png")
    settings = Settings(
        _env_file=None,
        runpod_base_url="http://example.test/v1",
        runpod_api_key="test-key",
        multimodal_content_order="image_first",
    )

    with OpenAIVLLMClient(settings) as client:
        response = client.complete(prompt="extract", image_paths=[image_path])

    content = fake_client.requests[0]["json"]["messages"][0]["content"]
    assert [part["type"] for part in content] == ["image_url", "text"]
    assert response.metadata["multimodal_content_order"] == "image_first"
