# ClaimBench

Local benchmark runner for medical claim extraction models served through Runpod/vLLM or Google Gemini API backends.

## Setup

```bash
uv lock
uv sync --group dev
cp .env.example .env
```

Set the Runpod values in `.env` before inference:

```bash
CLAIMBENCH_RUNPOD_BASE_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/v1
CLAIMBENCH_RUNPOD_API_KEY=<VLLM_API_KEY>
CLAIMBENCH_VLLM_METRICS_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/metrics
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true
CLAIMBENCH_MAX_TOKENS=4096
```

`CLAIMBENCH_VLLM_METRICS_URL` is required for `scripts/run_benchmark.py` because the main benchmark records server-side vLLM latency from `/metrics`.
When enabled, `CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true` sends the formal Pydantic schema to vLLM as a structured-output constraint instead of showing it to the model in the prompt.

## GLM-OCR Runpod/vLLM Setup

Use this when deploying `zai-org/GLM-OCR` on a Runpod pod behind the vLLM OpenAI-compatible API.

Terminal A, inside the current proxied SSH shell:

```bash
set -euxo pipefail

apt-get update
apt-get install -y git curl procps lsof
uv pip install --system -U git+https://github.com/huggingface/transformers.git

pkill -f "vllm serve" || true

MAX_IMAGES=10

nohup vllm serve zai-org/GLM-OCR \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "${VLLM_API_KEY}" \
  --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/glm-ocr-vllm.log 2>&1 &

tail -f /workspace/glm-ocr-vllm.log
```

For 300 DPI rendered images, the plain image-count limit may not reserve enough multimodal encoder cache. Use explicit image size hints when starting vLLM:

```bash
MAX_IMAGES=10

nohup vllm serve zai-org/GLM-OCR \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "${VLLM_API_KEY}" \
  --limit-mm-per-prompt "{\"image\":{\"count\":${MAX_IMAGES},\"width\":3300,\"height\":3350}}" \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/glm-ocr-vllm.log 2>&1 &
```

Terminal B, on your laptop, configure `.env` for GLM-OCR:

```bash
cat > .env <<'EOF'
CLAIMBENCH_RUNPOD_BASE_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/v1
CLAIMBENCH_RUNPOD_API_KEY=<VLLM_API_KEY>
CLAIMBENCH_VLLM_METRICS_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/metrics
CLAIMBENCH_MODEL_NAME=zai-org/GLM-OCR
CLAIMBENCH_INFERENCE_BACKEND=openai_vllm
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true
CLAIMBENCH_QIANFAN_THINKING_MODE=false
EOF
```

Verify the exposed Runpod endpoint from your laptop:

```bash
curl -sSf -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/v1/models

curl -sSf http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/metrics | head -n 20
```

## Qianfan-OCR Runpod/vLLM Setup

Use this when deploying `baidu/Qianfan-OCR` on a Runpod pod behind the vLLM OpenAI-compatible API. Qianfan-OCR should use `--trust-remote-code`. Do not install extra Transformers packages, the model card documents direct `vllm serve baidu/Qianfan-OCR --trust-remote-code`.

Terminal A, inside the Qianfan pod:

```bash
set -euxo pipefail

echo "VLLM_API_KEY=$VLLM_API_KEY"
echo "HF_HOME=$HF_HOME"
nvidia-smi

apt-get update
apt-get install -y curl procps lsof git

pkill -f "vllm serve" || true

MAX_IMAGES=10 

nohup vllm serve baidu/Qianfan-OCR \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "${VLLM_API_KEY}" \
  --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/qianfan-ocr-vllm.log 2>&1 &

tail -f /workspace/qianfan-ocr-vllm.log
```

For 300 DPI rendered images, the plain image-count limit may not reserve enough multimodal encoder cache. Use explicit image size hints when starting vLLM:

```bash
MAX_IMAGES=10 

nohup vllm serve baidu/Qianfan-OCR \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "${VLLM_API_KEY}" \
  --limit-mm-per-prompt "{\"image\":{\"count\":${MAX_IMAGES},\"width\":3300,\"height\":3350}}" \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/qianfan-ocr-vllm.log 2>&1 &
```

The above commands fail to parse the document with sample_id (gds_8dfa4e545887) as it exceeds the required context window of Qianfan-OCR the following commands allows to extend this window and perform complete benchmark over the whole evaluation set.

```bash
set -euxo pipefail

pkill -f "vllm serve" || true
sleep 2

export VLLM_ALLOW_LONG_MAX_MODEL_LEN=1
export CUDA_LAUNCH_BLOCKING=1

MAX_IMAGES=10

nohup vllm serve baidu/Qianfan-OCR \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "${VLLM_API_KEY}" \
  --limit-mm-per-prompt "{\"image\":${MAX_IMAGES}}" \
  --hf-overrides '{"rope_theta":1000000,"rope_scaling":{"rope_type":"yarn","factor":2.0,"original_max_position_embeddings":32768},"max_position_embeddings":65536}' \
  --max-model-len 65536 \
  --max-num-seqs 1 \
  --gpu-memory-utilization 0.95 \
  --generation-config vllm \
  --enable-request-id-headers \
  --enforce-eager \
  -O0 \
  > /workspace/qianfan-ocr-vllm.log 2>&1 &

echo $! > /workspace/qianfan-ocr-vllm.pid
tail -f /workspace/qianfan-ocr-vllm.log
```

Terminal B, on your laptop, configure `.env` for Qianfan-OCR:

```bash
cat > .env <<'EOF'
CLAIMBENCH_RUNPOD_BASE_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/v1
CLAIMBENCH_RUNPOD_API_KEY=<VLLM_API_KEY>
CLAIMBENCH_VLLM_METRICS_URL=http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/metrics
CLAIMBENCH_MODEL_NAME=baidu/Qianfan-OCR
CLAIMBENCH_INFERENCE_BACKEND=openai_vllm
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true
CLAIMBENCH_QIANFAN_THINKING_MODE=true
EOF
```

Verify the exposed Runpod endpoint from your laptop:

```bash
curl -sSf -H "Authorization: Bearer <VLLM_API_KEY>" \
  http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/v1/models

curl -sSf http://<PUBLIC_IP>:<EXTERNAL_TCP_PORT_FOR_9080>/metrics | head -n 20
```

Optional cost/provenance fields:

```bash
CLAIMBENCH_POD_RATE_PER_SECOND=0.0004166666666666667
CLAIMBENCH_STORAGE_PRORATION_USD=0
CLAIMBENCH_POD_GPU_SKU=
CLAIMBENCH_POD_REGION=
CLAIMBENCH_POD_ID=
```

For example, a `$1.50/hour` pod rate is `1.50 / 3600 = 0.0004166666666666667` dollars per second.

## Gemini 3 Flash Google AI Setup

Use this backend when running `gemini-3-flash-preview` through the Gemini Developer API / Google Generative AI API with Gemini native structured JSON output and medium thinking. Quality metrics use the same ClaimBench parser and scorer as GLM-OCR and Qianfan-OCR. Latency is client-side streaming latency because Gemini does not expose server histograms.

Configure `.env`:

```bash
cat > .env <<'EOF'
CLAIMBENCH_INFERENCE_BACKEND=google_gemini
CLAIMBENCH_MODEL_NAME=gemini-3-flash-preview

GOOGLE_GENERATIVE_AI_API_KEY=<YOUR_GOOGLE_AI_STUDIO_API_KEY>

CLAIMBENCH_GEMINI_THINKING_LEVEL=medium
CLAIMBENCH_GEMINI_MEDIA_RESOLUTION=medium
CLAIMBENCH_GEMINI_USE_PDF_INPUT=false
CLAIMBENCH_GEMINI_INPUT_TOKEN_RATE_PER_1M=0.50
CLAIMBENCH_GEMINI_OUTPUT_TOKEN_RATE_PER_1M=3.00
EOF
```

## Verify

```bash
uv run pytest
uv run ruff check .
```

## Build The Dataset

```bash
uv run python scripts/build_dataset.py --overwrite-rendered
```

This builds both named samples:

- `data/processed/sample-a/dataset.jsonl` with rendered pages under `data/processed/sample-a/rendered`
- `data/processed/sample-b/dataset.jsonl` with rendered pages under `data/processed/sample-b/rendered`

For `sample-a`, category scoring has four buckets: `cms-1450`, `cms-1500`, `gds`, and `miscellaneous`. Miscellaneous documents still use their real document-class prompt through `prompt_category`. For `sample-b`, category scoring follows the normal category-per-directory layout.

## Run Benchmark

Run one smoke sample first:

```bash
uv run python scripts/run_benchmark.py --sample sample-a --limit 1
uv run python scripts/run_benchmark.py --sample sample-b --limit 1
```

Run the full benchmark:

```bash
uv run python scripts/run_benchmark.py --sample sample-a
uv run python scripts/run_benchmark.py --sample sample-b
```

The benchmark runs sequentially, sends rendered pages plus the category prompt to the configured backend, stores raw predictions, writes readable parsed predictions, validates JSON/schema output, computes quality metrics, computes backend-appropriate latency and cost metrics, and saves plots under `data/runs/<model>_<sample>_<timestamp>/plots`.

For `openai_vllm`, latency includes inferred vLLM server metrics from `/metrics` plus client E2E latency. For `google_gemini`, latency includes client E2E latency measured around the streamed response.

Prediction artifacts:

- `predictions.jsonl` keeps raw model text and request/debug metadata for auditability.
- `parsed_predictions.json` keeps the normalized parsed claim, validity flags, and validation errors in pretty printed JSON for easier manual review.

Current plots:

- `key_f1_by_category.png`
- `value_similarity_by_category.png`
- `global_quality_metrics.png`
- `latency_p90_p95.png`
- `cost_summary.png`

## Generate Comparison Plots

```bash
uv run python scripts/generate_comparison_plots.py --overwrite
```

## Explore Data With marimo

Use the marimo notebook as an AI-first analysis workspace across selected parts
of `data/`. It only loads the directories you select and exposes clean DataFrames;
it intentionally avoids prebuilt analysis cells so you can ask marimo AI to create
the exact plots or tables you need.

```bash
uv sync --group dev
uv run marimo edit notebooks/data_explorer.py
```

Use an explicit data root if needed:

```bash
uv run marimo edit notebooks/data_explorer.py -- --root-dir data
```

Run it as a read-only app:

```bash
uv run marimo run notebooks/data_explorer.py -- --root-dir data
```

The notebook exposes these DataFrames for manual analysis or marimo AI prompts:

- `files_df`
- `runs_df`
- `global_df`
- `category_df`
- `sample_df`
- `predictions_df`
- `datasets_df`
- `raw_files_df`
- `joined_df`

Configure marimo AI with your Google AI Studio key in your user-level marimo
configuration, not in this repo:

```bash
uv run marimo config show
```

In the printed `marimo.toml`, add:

```toml
[ai.models]
chat_model = "google/gemini-2.5-pro"
edit_model = "google/gemini-2.5-pro"

[ai.google]
api_key = "AI..."
```

Then open the notebook, select the run/processed/raw directories to load, and ask
marimo AI to create cells using loaded variables. Examples:

```text
Using @sample_df and @predictions_df, compare invalid schema rate by model and category.
```

```text
Using @category_df, create a grouped bar chart of key_f1 by category and model.
```

```text
Using @joined_df, find documents where Qianfan has higher key_f1 than GLM but lower value_similarity_score.
```

```text
Using @datasets_df and @raw_files_df, verify that every processed sample has rendered images and a matching raw PDF.
```

## Recompute Metrics

```bash
uv run python scripts/run_quality.py data/runs/<run_id>/predictions.jsonl data/runs/<run_id>
uv run python scripts/run_latency.py data/runs/<run_id>/sample_metrics.jsonl data/runs/<run_id>/latency_metrics.json
```
