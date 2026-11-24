# RunPod serverless worker: Gemma 4 E4B CMS-1500

This is the worker behind the production RunPod endpoint `gemma4-e4b-cms1500-queue`.
The FCH claim parser sends CMS-1500 claims of up to 3 pages here; anything else, and
any failure here, goes to Gemini instead.

- `Dockerfile`: the `vllm/vllm-openai:cu129-nightly` base image plus the RunPod SDK and `handler.py`.
- `handler.py`: starts vLLM inside the worker, waits until it is healthy, runs an image
  warm-up request, then forwards RunPod jobs to the local OpenAI-compatible server.

## Request formats

Every job is `{"input": {...}}` with one of:

| Input | What it does |
|---|---|
| `{"_op": "health"}` | Returns readiness: `ready`, `model_ready`, `vllm_health`, `models_ok`, `last_warmup_error` |
| `{"_op": "warmup"}` | Runs the warm-up request; jobs are refused until it has succeeded once |
| `{"openai": {"messages": [...], ...}}` | Passed to `/v1/chat/completions` (no streaming) |
| `{"messages": [...], "sampling_params": {...}}` | Chat completion; defaults `max_tokens=2048`, `temperature=0` |
| `{"prompt": "...", "sampling_params": {...}}` | Text completion with the same defaults |

The served model name is always forced to `SERVED_MODEL_NAME`.

## Live endpoint settings (read from the RunPod API on 2026-11-24)

These live only in the RunPod console. Keep this table up to date when you change them.

| Setting | Value |
|---|---|
| Endpoint | `gemma4-e4b-cms1500-queue`, 0 to 1 workers, idle timeout 3000 s, queue-delay scaling at 5 s |
| Container | 80 GB disk, no network volume, no registry credentials |
| GPU pools | `ADA_48_PRO`, `ADA_32_PRO`, `AMPERE_24`, excluding RTX 3090, RTX A5000, RTX 4090, A40, RTX A6000 and a B300 MIG slice |
| Image | `docker.io/alisafdar420/gemma4-e4b-runpod-queue-vllm:cu129-8192-v2` (public, 11.8 GB, pushed 2026-06-30) |
| `MODEL_ID` | `carbonteq/gemma4-e4b-cms1500-merged` |
| `SERVED_MODEL_NAME` | `gemma-r32-fp8-mtp2-concurrency3` |
| `DTYPE` | `bfloat16` |
| `QUANTIZATION` | `fp8_per_tensor` |
| `QUANTIZATION_CONFIG` | `{"linear":"fp8_per_tensor","ignore":["re:.*vision_tower.*","re:.*embed_vision.*","re:.*audio_tower.*","re:.*embed_audio.*","re:.*patch_embedder.*"]}` |
| `KV_CACHE_DTYPE` | `fp8` |
| `MAX_MODEL_LEN` | `4096` (the Dockerfile default is 8192; the endpoint overrides it) |
| `GPU_MEMORY_UTILIZATION` | `0.94` |
| `MAX_NUM_SEQS` / `MAX_NUM_BATCHED_TOKENS` | `3` / `8192` |
| `LIMIT_MM_PER_PROMPT` | `{"image":3,"audio":0,"video":0}` |
| `MM_PROCESSOR_KWARGS` | `{"max_soft_tokens":280}` |
| `SPECULATIVE_CONFIG` | `{"method":"mtp","model":"google/gemma-4-E4B-it-assistant","num_speculative_tokens":2}` |
| `RUNPOD_HANDLER_CONCURRENCY` | `3` |
| `HANDLER_VERSION` | `v2-readiness-warmup` |
| `REQUIRE_IMAGE_WARMUP` | `true` |

The endpoint also sets `VLLM_API_KEY`, `VLLM_INTERNAL_PORT`, `VLLM_STARTUP_TIMEOUT`,
`TOKENIZERS_PARALLELISM`, `TORCHINDUCTOR_CACHE_DIR`, `HF_HOME`, `HUGGINGFACE_HUB_CACHE`,
`TRANSFORMERS_CACHE`, `VLLM_HEALTH_TIMEOUT_S` and `WARMUP_TIMEOUT_S`.

There is no `HF_TOKEN`, so the model is downloaded anonymously. Keep
`carbonteq/gemma4-e4b-cms1500-merged` public, or add `HF_TOKEN` to the endpoint before
making it private.

## Moving the image to the client's registry

The live image sits on a personal Docker Hub account. Copy it, unchanged, into the
client's Artifact Registry and point the endpoint at the copy. Don't rebuild it: the
`cu129-nightly` base tag has moved since June, so a rebuild would ship a different vLLM.

```bash
SRC=docker.io/alisafdar420/gemma4-e4b-runpod-queue-vllm:cu129-8192-v2
DST=us-central1-docker.pkg.dev/dev-fch/docker-images/gemma4-e4b-runpod-queue-vllm:cu129-8192-v2

gcloud auth configure-docker us-central1-docker.pkg.dev
docker pull "$SRC"
docker tag "$SRC" "$DST"
docker push "$DST"
```

Then:

1. Create a service account in `dev-fch` with the Artifact Registry Reader role and download a JSON key for it.
2. In the RunPod console, add a container registry credential with username `_json_key`
   and the full contents of that JSON key as the password.
3. Edit the endpoint `gemma4-e4b-cms1500-queue`: set the container image to `$DST` and
   select that credential. Leave every environment variable as it is.
4. Check a fresh worker starts and reports ready:

```bash
curl -s -X POST "https://api.runpod.ai/v2/$RUNPOD_ENDPOINT_ID/runsync" \
  -H "Authorization: Bearer $RUNPOD_API_KEY" -H "Content-Type: application/json" \
  -d '{"input": {"_op": "health"}}'
```

Update the image row above once it is done.

## Building a new image

Only rebuild when you mean to change vLLM or the handler. Pin the base image by digest
first, then build and test on a single worker before switching the endpoint:

```bash
docker build -t <registry>/gemma4-e4b-runpod-queue-vllm:<new-tag> deploy/runpod-worker
docker push <registry>/gemma4-e4b-runpod-queue-vllm:<new-tag>
```
