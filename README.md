# ClaimBench

Local benchmark runner for medical claim extraction models served through Runpod/vLLM or Google GenAI API backends.

## Interpreting Benchmark Metrics

ClaimBench evaluates each model as a structured medical-claim extraction system. A good model must return valid JSON, follow the claim schema, populate the correct fields, extract accurate values, avoid inventing values for fields that should be null, and remain practical in latency and cost.

No single metric tells the full story, so metrics should be read together:


| Metric                    | What it tells you                                                                                                                                                       |
| ------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `json_valid`              | Whether the model returned parseable JSON.                                                                                                                              |
| `schema_valid`            | Whether the JSON matches the required Claim schema.                                                                                                                     |
| `key_precision`           | Of the fields the model filled, how many should have been filled. Low precision means overfilling or hallucinated fields.                                               |
| `key_recall`              | Of the fields that should have been filled, how many the model found. Low recall means missing expected claim data.                                                     |
| `key_f1`                  | Balanced structure score between precision and recall. This is the best single metric for field completeness.                                                           |
| `value_similarity_score`  | For fields present in both prediction and ground truth, how many values were correct after normalization. Missing fields are penalized by recall, not value similarity. |
| `null_hallucination_rate` | How often the model filled a field that should have been null. Lower is better.                                                                                         |
| `null_specificity`        | How often the model correctly left expected-null fields null. Higher is better.                                                                                         |


`value_similarity_score` only evaluates matched populated fields. For example, if the ground truth has `middleName = "ALI"` and the model returns `null`, value similarity is not directly reduced because there is no matched value to compare. Instead, `key_recall` goes down because the model missed an expected field.

Macro scores in `global_metrics.json` first average results within each document category, then average across categories. This prevents large categories like CMS-1500 or CMS-1450 from hiding performance on smaller categories.

A practical reading order is:

1. Check `json_valid` and `schema_valid` first.
2. Use `key_f1` to judge structural completeness.
3. Split into `key_precision` and `key_recall` to see overfilling vs missing fields.
4. Use `value_similarity_score` to judge value correctness.
5. Use `null_specificity` and `null_hallucination_rate` to judge whether the model invents missing values.
6. Compare latency p50/p95 and cost to decide whether the model is practical to run.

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

## Google GenAI / Google AI Studio Setup

Use this backend for Google AI Studio / Gemini API models supported by the `google-genai` SDK, such as `gemini-3-flash-preview` and `gemma-4-31b-it`. Quality metrics use the same ClaimBench parser and scorer as vLLM models. Latency is client-side streaming latency because Google GenAI does not expose vLLM-style server histograms.

Configure `.env`:

```bash
cat > .env <<'EOF'
CLAIMBENCH_INFERENCE_BACKEND=google_genai
CLAIMBENCH_MODEL_NAME=gemini-3-flash-preview

GOOGLE_GENERATIVE_AI_API_KEY=<YOUR_GOOGLE_AI_STUDIO_API_KEY>

CLAIMBENCH_GOOGLE_THINKING_LEVEL=medium
CLAIMBENCH_GOOGLE_MEDIA_RESOLUTION=medium
CLAIMBENCH_GOOGLE_USE_PDF_INPUT=false
CLAIMBENCH_GOOGLE_INPUT_TOKEN_RATE_PER_1M=0.50
CLAIMBENCH_GOOGLE_OUTPUT_TOKEN_RATE_PER_1M=3.00
EOF
```

For Gemma 4 31B IT, use `minimal` as the no-thinking variant and `high` as the thinking variant:

```bash
# No thinking
CLAIMBENCH_INFERENCE_BACKEND=google_genai \
CLAIMBENCH_MODEL_NAME=gemma-4-31b-it \
GOOGLE_GENERATIVE_AI_API_KEY=<YOUR_GOOGLE_AI_STUDIO_API_KEY> \
CLAIMBENCH_GOOGLE_THINKING_LEVEL=minimal \
CLAIMBENCH_GOOGLE_MEDIA_RESOLUTION=medium \
CLAIMBENCH_MAX_TOKENS=24576 \
uv run python scripts/run_benchmark.py --sample sample-b --runs-suite sample-b-gemma4

# Thinking
CLAIMBENCH_INFERENCE_BACKEND=google_genai \
CLAIMBENCH_MODEL_NAME=gemma-4-31b-it \
GOOGLE_GENERATIVE_AI_API_KEY=<YOUR_GOOGLE_AI_STUDIO_API_KEY> \
CLAIMBENCH_GOOGLE_THINKING_LEVEL=high \
CLAIMBENCH_GOOGLE_MEDIA_RESOLUTION=medium \
CLAIMBENCH_MAX_TOKENS=24576 \
uv run python scripts/run_benchmark.py --sample sample-b --runs-suite sample-b-gemma4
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

The script scans a run suite, keeps the **latest run per configuration variant** (same model name is not collapsed when thinking mode, Google thinking level, or other recorded toggles differ), and writes CSV summaries plus plots under that suite's `comparison_plots/` directory. Global latency uses vLLM **server** E2E quantiles for `openai_vllm` and **client** streaming E2E for `google_genai`; plots are titled **Latency** only. Per-category latency means `sample_metrics.jsonl` rows grouped by `category` (same server/client rule). Macro quality bars use **variant** labels (for example `Qianfan-OCR (thinking)` vs `(no thinking)`).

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

## Prediction Review App

Run the local API:

```bash
uv run python scripts/run_prediction_review_app.py
```

Run the React UI in another terminal:

```bash
cd apps/prediction-review
npm install
npm run dev
```

Open `http://127.0.0.1:5173`. The app lets you select a run suite, model variant, document class, and document; it loads the original PDF, recomputes the prompt from current prompt files, shows read-only ground truth, and lets you manually save edited prompt/prediction review records under `.claimbench-review/`. Benchmark artifacts are not modified.

## Recompute Metrics

Recompute **quality** aggregates (`sample_metrics.jsonl`, `category_metrics.csv`, `null_field_metrics.csv`, `global_metrics.json`) from an existing `predictions.jsonl` without calling the model again. `latency_metrics.json` is only written when you run the benchmark (`scripts/run_benchmark.py`).

```bash
uv run python scripts/run_quality.py \
  data/runs/<suite>/<run_folder>/predictions.jsonl \
  data/runs/<suite>/<run_folder>
```

