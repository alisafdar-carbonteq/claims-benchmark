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

By default, new runs are grouped under a run suite for the selected sample:

```text
data/runs/<sample>/<model>_<sample>_<timestamp>/
```

Use `CLAIMBENCH_RUNS_SUITE` or `--runs-suite` to group an experiment under a named suite:

```bash
uv run python scripts/run_benchmark.py \
  --sample sample-b \
  --runs-suite sample-b-prompt-v1-null-metrics
```

This writes under:

```text
data/runs/sample-b-prompt-v1-null-metrics/<model>_sample-b_<timestamp>/
```

For `openai_vllm`, latency includes inferred vLLM server metrics from `/metrics` plus client E2E latency. For `google_gemini`, latency includes client E2E latency measured around the streamed response.

Quality metrics include key precision, key recall, key F1, and value similarity. Null-safety metrics are reported separately: `null_hallucination_rate` measures how often a model filled a field that should be null, while `null_specificity` measures how often it correctly left expected-null fields null. Interpret both beside `key_recall` and schema validity because a model can improve abstention by extracting too little.

Prediction artifacts:

- `predictions.jsonl` keeps raw model text and request/debug metadata for auditability.
- `parsed_predictions.json` keeps the normalized parsed claim, validity flags, and validation errors in pretty printed JSON for easier manual review.

Current plots:

- `key_f1_by_category.png`
- `value_similarity_by_category.png`
- `global_quality_metrics.png`
- `null_hallucination_by_category.png`
- `null_specificity_by_category.png`
- `null_safety_metrics.png`
- `latency_p90_p95.png`
- `cost_summary.png`

## Generate Comparison Plots

The script scans a run suite, keeps the **latest run per configuration variant** (same model name is not collapsed when thinking mode, Gemini thinking level, or other recorded toggles differ), and writes CSV summaries plus plots under that suite's `comparison_plots/` directory. Global latency uses vLLM **server** E2E quantiles for `openai_vllm` and **client** streaming E2E for `google_gemini`; plots are titled **Latency** only. Per-category latency means `sample_metrics.jsonl` rows grouped by `category` (same server/client rule). Macro quality bars use **variant** labels (for example `Qianfan-OCR (thinking)` vs `(no thinking)`).

```bash
uv run python scripts/generate_comparison_plots.py \
  --runs-suite sample-b-prompt-v1-null-metrics \
  --overwrite
```

## Generate Analysis Report

Generate a marimo report notebook inside a run suite:

```bash
uv run python scripts/generate_analysis_report.py \
  --runs-suite sample-b-prompt-v0-metrics \
  --overwrite
```

This writes:

```text
data/runs/sample-b-prompt-v1-null-metrics/analysis_report.py
data/runs/sample-b-prompt-v1-null-metrics/report_config.json
```

Open the generated report (Edit Mode):

```bash
uv run marimo edit data/runs/sample-b-prompt-v0-metrics/analysis_report.py
```
Open the generated report (Read Mode):

```bash
uv run marimo run data/runs/sample-b-prompt-v0-metrics/analysis_report.py
```

## Recompute Metrics

Recompute **quality** aggregates (`sample_metrics.jsonl`, `category_metrics.csv`, `null_field_metrics.csv`, `global_metrics.json`) from an existing `predictions.jsonl` without calling the model again. `latency_metrics.json` is only written when you run the benchmark (`scripts/run_benchmark.py`).

```bash
uv run python scripts/run_quality.py \
  data/runs/<suite>/<run_folder>/predictions.jsonl \
  data/runs/<suite>/<run_folder>
```
