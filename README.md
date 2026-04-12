# ClaimBench

Local benchmark runner for medical claim extraction models served remotely through a Runpod/vLLM OpenAI-compatible endpoint.

## Setup

```bash
uv lock
uv sync --group dev
cp .env.example .env
```

Set the Runpod values in `.env` before inference:

```bash
CLAIMBENCH_RUNPOD_BASE_URL=https://<pod-endpoint>/v1
CLAIMBENCH_RUNPOD_API_KEY=<api-key>
CLAIMBENCH_VLLM_METRICS_URL=https://<pod-endpoint>/metrics
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true
CLAIMBENCH_MAX_TOKENS=4096
```

`CLAIMBENCH_VLLM_METRICS_URL` is required for `scripts/run_benchmark.py` because the main benchmark records server-side vLLM latency from `/metrics`.
`CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true` is recommended for GLM-OCR because the formal Pydantic schema is sent to vLLM as a structured-output constraint instead of being shown to the model in the prompt.

Optional cost/provenance fields:

```bash
CLAIMBENCH_POD_RATE_PER_SECOND=0.0004166666666666667
CLAIMBENCH_STORAGE_PRORATION_USD=0
CLAIMBENCH_POD_GPU_SKU=
CLAIMBENCH_POD_REGION=
CLAIMBENCH_POD_ID=
```

For example, a `$1.50/hour` pod rate is `1.50 / 3600 = 0.0004166666666666667` dollars per second.

## Verify

```bash
uv run pytest
uv run ruff check .
```

## Build The Dataset

```bash
uv run python scripts/build_dataset.py --overwrite-rendered
```

This reads `data/raw/Evaluation-Baseline-Dataset`, renders each PDF page to `data/processed/rendered/<category>/<pdfClaimId>/001.png`, and writes `data/processed/dataset.jsonl`.

The generated JSONL uses canonical category slugs:

- `adam_bressler`
- `cms-1450`
- `cms-1500`
- `gds`
- `manuel_castro`
- `suwanee-foot-ankle-specialist`

## Run Benchmark

Run one smoke sample first:

```bash
uv run python scripts/run_benchmark.py --limit 1
```

Inspect the newest smoke result:

```bash
LATEST_RUN=$(ls -1dt data/runs/* | head -n 1)
uv run python -m json.tool <(tail -n 1 "$LATEST_RUN/predictions.jsonl")
```

Run the full benchmark:

```bash
uv run python scripts/run_benchmark.py
```

The benchmark runs sequentially, sends rendered pages plus the category prompt to the model, stores raw predictions, writes readable parsed predictions, validates JSON/schema output, computes quality metrics, diffs vLLM `/metrics` histograms for per-request latency, computes cost metrics, and saves plots under `data/runs/<run_id>/plots`.

Prediction artifacts:

- `predictions.jsonl` keeps raw model text and request/debug metadata for auditability.
- `parsed_predictions.json` keeps the normalized parsed claim, validity flags, and validation errors in pretty printed JSON for easier manual review.

Current plots:

- `key_f1_by_category.png`
- `value_similarity_by_category.png`
- `global_quality_metrics.png`
- `latency_p90_p95.png`
- `cost_summary.png`

## Recompute Metrics

```bash
uv run python scripts/run_quality.py data/runs/<run_id>/predictions.jsonl data/runs/<run_id>
uv run python scripts/run_latency.py data/runs/<run_id>/sample_metrics.jsonl data/runs/<run_id>/latency_metrics.json
```
