import asyncio
import base64
import json
import os
import signal
import subprocess
import sys
import time
from typing import Any, Dict, Tuple

import httpx
import runpod


HANDLER_VERSION = os.getenv("HANDLER_VERSION", "v2-readiness-warmup")

MODEL_ID = os.getenv("MODEL_ID", "carbonteq/gemma4-e4b-cms1500-merged")
SERVED_MODEL_NAME = os.getenv(
    "SERVED_MODEL_NAME",
    "gemma-r32-fp8-mtp2-concurrency3",
)

VLLM_API_KEY = os.getenv("VLLM_API_KEY", "EMPTY")
VLLM_HOST = "127.0.0.1"
VLLM_PORT = int(os.getenv("VLLM_INTERNAL_PORT", "9080"))
VLLM_BASE_URL = f"http://{VLLM_HOST}:{VLLM_PORT}"

RUNPOD_HANDLER_CONCURRENCY = int(os.getenv("RUNPOD_HANDLER_CONCURRENCY", "3"))
VLLM_STARTUP_TIMEOUT = int(os.getenv("VLLM_STARTUP_TIMEOUT", "900"))
VLLM_HEALTH_TIMEOUT = float(os.getenv("VLLM_HEALTH_TIMEOUT_S", "2.0"))
WARMUP_TIMEOUT = float(os.getenv("WARMUP_TIMEOUT_S", "180.0"))
REQUIRE_IMAGE_WARMUP = os.getenv("REQUIRE_IMAGE_WARMUP", "true").lower() in {
    "1",
    "true",
    "yes",
}

# A tiny 1x1 PNG. Used only to force the multimodal image path to initialize.
ONE_PIXEL_PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+/p9sAAAAASUVORK5CYII="
)

vllm_process: subprocess.Popen | None = None
semaphore = asyncio.Semaphore(RUNPOD_HANDLER_CONCURRENCY)

MODEL_READY = False
MODEL_READY_AT: float | None = None
LAST_WARMUP_ERROR: str | None = None


def getenv(name: str, default: str) -> str:
    return os.getenv(name, default)


def setup_environment() -> None:
    """
    Use RunPod model cache when mounted. Do not force offline mode because
    the MTP assistant model may still need to download.
    """
    os.environ.setdefault("HF_HOME", "/runpod-volume/huggingface-cache")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/runpod-volume/huggingface-cache/hub")
    os.environ.setdefault("TRANSFORMERS_CACHE", "/runpod-volume/huggingface-cache/hub")
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/workspace/.cache/torchinductor")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    if os.getenv("HF_TOKEN") and not os.getenv("HUGGING_FACE_HUB_TOKEN"):
        os.environ["HUGGING_FACE_HUB_TOKEN"] = os.environ["HF_TOKEN"]

    os.makedirs("/workspace/logs", exist_ok=True)
    os.makedirs(os.environ["HF_HOME"], exist_ok=True)
    os.makedirs(os.environ["TORCHINDUCTOR_CACHE_DIR"], exist_ok=True)
    os.makedirs("/workspace/.cache/vllm", exist_ok=True)


def build_vllm_command() -> list[str]:
    return [
        "vllm",
        "serve",
        MODEL_ID,
        "--served-model-name",
        SERVED_MODEL_NAME,
        "--host",
        VLLM_HOST,
        "--port",
        str(VLLM_PORT),
        "--api-key",
        VLLM_API_KEY,
        "--dtype",
        getenv("DTYPE", "bfloat16"),
        "--quantization",
        getenv("QUANTIZATION", "fp8_per_tensor"),
        "--quantization-config",
        getenv(
            "QUANTIZATION_CONFIG",
            '{"linear":"fp8_per_tensor","ignore":["re:.*vision_tower.*","re:.*embed_vision.*","re:.*audio_tower.*","re:.*embed_audio.*","re:.*patch_embedder.*"]}',
        ),
        "--kv-cache-dtype",
        getenv("KV_CACHE_DTYPE", "fp8"),
        "--max-model-len",
        getenv("MAX_MODEL_LEN", "8192"),
        "--gpu-memory-utilization",
        getenv("GPU_MEMORY_UTILIZATION", "0.94"),
        "--max-num-seqs",
        getenv("MAX_NUM_SEQS", "3"),
        "--max-num-batched-tokens",
        getenv("MAX_NUM_BATCHED_TOKENS", "8192"),
        "--enable-prefix-caching",
        "--enable-chunked-prefill",
        "--limit-mm-per-prompt",
        getenv("LIMIT_MM_PER_PROMPT", '{"image":3,"audio":0,"video":0}'),
        "--mm-processor-kwargs",
        getenv("MM_PROCESSOR_KWARGS", '{"max_soft_tokens":280}'),
        "--generation-config",
        "vllm",
        "--enable-request-id-headers",
        "--speculative-config",
        getenv(
            "SPECULATIVE_CONFIG",
            '{"method":"mtp","model":"google/gemma-4-E4B-it-assistant","num_speculative_tokens":2}',
        ),
        "-O2",
    ]


def start_vllm() -> None:
    global vllm_process

    setup_environment()

    cmd = build_vllm_command()
    print(f"[{HANDLER_VERSION}] Starting vLLM:", " ".join(cmd), flush=True)

    vllm_process = subprocess.Popen(
        cmd,
        stdout=sys.stdout,
        stderr=sys.stderr,
        env=os.environ.copy(),
        preexec_fn=os.setsid,
    )


async def check_vllm_health(timeout: float = VLLM_HEALTH_TIMEOUT) -> bool:
    if vllm_process is None or vllm_process.poll() is not None:
        return False

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(f"{VLLM_BASE_URL}/health")
        return response.status_code == 200
    except Exception:
        return False


async def get_vllm_models(timeout: float = VLLM_HEALTH_TIMEOUT) -> dict[str, Any] | None:
    if vllm_process is None or vllm_process.poll() is not None:
        return None

    try:
        async with httpx.AsyncClient(timeout=timeout) as client:
            response = await client.get(
                f"{VLLM_BASE_URL}/v1/models",
                headers={"Authorization": f"Bearer {VLLM_API_KEY}"},
            )
        if response.status_code == 200:
            return response.json()
        return None
    except Exception:
        return None


async def post_vllm_chat(payload: dict[str, Any], timeout: float) -> httpx.Response:
    async with httpx.AsyncClient(timeout=timeout) as client:
        return await client.post(
            f"{VLLM_BASE_URL}/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {VLLM_API_KEY}",
                "Content-Type": "application/json",
            },
            json=payload,
        )


async def perform_vllm_warmup() -> None:
    """
    This is stricter than vLLM /health.
    It proves:
      1. vLLM HTTP server is alive.
      2. /v1/models is available.
      3. Text generation works.
      4. Optional image path works, which matters for CMS-1500 image parsing.
    """
    global MODEL_READY, MODEL_READY_AT, LAST_WARMUP_ERROR

    MODEL_READY = False
    MODEL_READY_AT = None
    LAST_WARMUP_ERROR = None

    print(f"[{HANDLER_VERSION}] Waiting for vLLM /health...", flush=True)

    start = time.monotonic()
    while True:
        if vllm_process is not None and vllm_process.poll() is not None:
            raise RuntimeError(f"vLLM exited during startup with code {vllm_process.returncode}")

        if await check_vllm_health(timeout=2.0):
            break

        if time.monotonic() - start > VLLM_STARTUP_TIMEOUT:
            raise TimeoutError(f"vLLM did not become healthy within {VLLM_STARTUP_TIMEOUT} seconds")

        await asyncio.sleep(2)

    print(f"[{HANDLER_VERSION}] vLLM /health OK. Checking /v1/models...", flush=True)

    models = await get_vllm_models(timeout=10.0)
    if not models:
        raise RuntimeError("vLLM /v1/models did not return successfully")

    print(f"[{HANDLER_VERSION}] /v1/models OK. Running text warmup...", flush=True)

    text_payload = {
        "model": SERVED_MODEL_NAME,
        "messages": [{"role": "user", "content": "Return only OK."}],
        "max_tokens": 4,
        "temperature": 0,
    }

    text_response = await post_vllm_chat(text_payload, timeout=WARMUP_TIMEOUT)
    if text_response.status_code != 200:
        LAST_WARMUP_ERROR = text_response.text
        raise RuntimeError(f"Text warmup failed: {text_response.status_code} {text_response.text}")

    if REQUIRE_IMAGE_WARMUP:
        print(f"[{HANDLER_VERSION}] Running image warmup...", flush=True)

        img = "data:image/png;base64," + ONE_PIXEL_PNG_BASE64
        image_payload = {
            "model": SERVED_MODEL_NAME,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": img}},
                        {"type": "text", "text": "Return only OK."},
                    ],
                }
            ],
            "max_tokens": 4,
            "temperature": 0,
        }

        image_response = await post_vllm_chat(image_payload, timeout=WARMUP_TIMEOUT)
        if image_response.status_code != 200:
            LAST_WARMUP_ERROR = image_response.text
            raise RuntimeError(
                f"Image warmup failed: {image_response.status_code} {image_response.text}"
            )

    MODEL_READY = True
    MODEL_READY_AT = time.time()
    LAST_WARMUP_ERROR = None

    print(
        f"[{HANDLER_VERSION}] MODEL_READY=True at {MODEL_READY_AT}. Worker is now safe for real jobs.",
        flush=True,
    )


async def wait_for_vllm_ready() -> None:
    await perform_vllm_warmup()


def force_served_model_name(payload: dict[str, Any]) -> dict[str, Any]:
    """
    Avoid vLLM 404s when clients send an alias like gemma-r32.
    This endpoint serves exactly one model, so force the correct vLLM model name.
    """
    payload = dict(payload)
    payload["model"] = SERVED_MODEL_NAME
    return payload


def normalize_chat_payload(job_input: Dict[str, Any]) -> Tuple[str, Dict[str, Any]]:
    """
    Supported input styles:

    1) OpenAI-style:
       {"input": {"openai": {"messages": [...], "max_tokens": 64}}}

    2) Simple chat:
       {"input": {"messages": [...], "sampling_params": {"max_tokens": 64}}}

    3) Simple completion:
       {"input": {"prompt": "...", "sampling_params": {"max_tokens": 64}}}
    """
    if "openai" in job_input:
        payload = dict(job_input["openai"])
        if payload.get("stream"):
            raise ValueError("stream=true is not supported by this queue-based handler.")
        payload = force_served_model_name(payload)

        if "messages" in payload:
            return "/v1/chat/completions", payload
        if "prompt" in payload:
            return "/v1/completions", payload

        raise ValueError("input.openai must contain either messages or prompt")

    sampling_params = dict(job_input.get("sampling_params", {}))

    # Allow either top-level max_tokens/temperature or sampling_params.
    for key in [
        "max_tokens",
        "temperature",
        "top_p",
        "top_k",
        "stop",
        "presence_penalty",
        "frequency_penalty",
        "repetition_penalty",
    ]:
        if key in job_input and key not in sampling_params:
            sampling_params[key] = job_input[key]

    if "messages" in job_input:
        payload = {
            "model": SERVED_MODEL_NAME,
            "messages": job_input["messages"],
            **sampling_params,
        }
        payload.setdefault("max_tokens", 2048)
        payload.setdefault("temperature", 0)
        return "/v1/chat/completions", payload

    if "prompt" in job_input:
        payload = {
            "model": SERVED_MODEL_NAME,
            "prompt": job_input["prompt"],
            **sampling_params,
        }
        payload.setdefault("max_tokens", 2048)
        payload.setdefault("temperature", 0)
        return "/v1/completions", payload

    raise ValueError("input must contain one of: _op, openai, messages, or prompt")


async def call_local_vllm(path: str, payload: dict[str, Any], timeout: float | None = None) -> dict[str, Any]:
    headers = {
        "Authorization": f"Bearer {VLLM_API_KEY}",
        "Content-Type": "application/json",
    }

    async with httpx.AsyncClient(timeout=timeout) as client:
        response = await client.post(
            f"{VLLM_BASE_URL}{path}",
            headers=headers,
            json=payload,
        )

    try:
        body = response.json()
    except Exception:
        body = response.text

    if response.status_code >= 400:
        return {
            "error": "vLLM request failed",
            "status_code": response.status_code,
            "body": body,
        }

    return body


async def handler(job: Dict[str, Any]) -> Dict[str, Any]:
    async with semaphore:
        job_input = job.get("input", {}) or {}
        op = job_input.get("_op")

        if op == "health":
            vllm_http_ok = await check_vllm_health()
            models = await get_vllm_models() if vllm_http_ok else None

            return {
                "handler_version": HANDLER_VERSION,
                "ready": bool(MODEL_READY and vllm_http_ok and models),
                "model_ready": MODEL_READY,
                "model_ready_at": MODEL_READY_AT,
                "vllm_health": vllm_http_ok,
                "models_ok": bool(models),
                "model": SERVED_MODEL_NAME,
                "vllm_process_alive": bool(vllm_process is not None and vllm_process.poll() is None),
                "last_warmup_error": LAST_WARMUP_ERROR,
            }

        if op == "warmup":
            try:
                await perform_vllm_warmup()
                return {
                    "handler_version": HANDLER_VERSION,
                    "ready": MODEL_READY,
                    "model_ready_at": MODEL_READY_AT,
                    "model": SERVED_MODEL_NAME,
                }
            except Exception as exc:
                return {
                    "handler_version": HANDLER_VERSION,
                    "ready": False,
                    "error": f"{type(exc).__name__}: {exc}",
                    "last_warmup_error": LAST_WARMUP_ERROR,
                }

        if vllm_process is None or vllm_process.poll() is not None:
            return {
                "error": "vLLM is not running",
                "returncode": None if vllm_process is None else vllm_process.returncode,
            }

        if not MODEL_READY:
            return {
                "error": "Model is not warmed yet",
                "ready": False,
                "hint": "Send {'input': {'_op': 'warmup'}} or wait for worker startup to complete.",
            }

        try:
            path, payload = normalize_chat_payload(job_input)
        except Exception as exc:
            return {"error": f"Invalid input: {exc}"}

        return await call_local_vllm(path, payload, timeout=None)


def concurrency_modifier(current_concurrency: int) -> int:
    """
    Let one worker handle up to 3 concurrent jobs.
    vLLM itself is capped with MAX_NUM_SEQS=3.
    """
    return RUNPOD_HANDLER_CONCURRENCY


def shutdown(signum, frame):
    global vllm_process
    print(f"[{HANDLER_VERSION}] Received signal {signum}. Shutting down.", flush=True)

    if vllm_process is not None and vllm_process.poll() is None:
        try:
            os.killpg(os.getpgid(vllm_process.pid), signal.SIGTERM)
        except Exception:
            vllm_process.terminate()

    sys.exit(0)


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, shutdown)
    signal.signal(signal.SIGINT, shutdown)

    print(f"[{HANDLER_VERSION}] Booting worker.", flush=True)

    start_vllm()

    # Critical: do not call runpod.serverless.start until vLLM has passed
    # a real generation warmup. This prevents RunPod from showing the worker
    # as ready while your model is still effectively cold.
    asyncio.run(wait_for_vllm_ready())

    print(
        f"[{HANDLER_VERSION}] Starting RunPod queue worker with concurrency={RUNPOD_HANDLER_CONCURRENCY}",
        flush=True,
    )

    runpod.serverless.start(
        {
            "handler": handler,
            "concurrency_modifier": concurrency_modifier,
        }
    )