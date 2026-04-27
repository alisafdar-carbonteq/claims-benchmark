# RunPod SFT And Inference Commands

Use Secure Cloud A100 80GB pods. Attach a network volume at `/workspace` when you
want checkpoints and rendered images to survive pod deletion.

ClaimBench runtime dependencies.

Set these variables before running the commands:

```bash
export HF_NAMESPACE="<your-hf-user-or-org>"
export HF_TOKEN="<your-hf-write-token>"
export WANDB_API_KEY="<your-wandb-api-key>"
export WANDB_PROJECT="claimbench-sft"
export VLLM_API_KEY="<choose-a-vllm-api-key>"
export REPO_URL="<your-git-repo-url>"
export HF_HUB_ENABLE_HF_TRANSFER=1
```

## Build And Upload The SFT Dataset

Run this locally from the repo checkout that has `data/raw/FCH-Dataset`:

```bash
cd /path/to/claims-benchmark

uv sync --group dev
uv pip install -U datasets huggingface_hub hf_transfer

HF_TOKEN="$HF_TOKEN" \
uv run python scripts/build_sft_dataset.py \
  --overwrite-rendered \
  --push-to-hub \
  --canonical-repo-id "$HF_NAMESPACE/fch-cms1500-vlm-sft-canonical" \
  --gemma-repo-id "$HF_NAMESPACE/fch-cms1500-gemma4-e4b-it-sft" \
  --qianfan-repo-id "$HF_NAMESPACE/fch-cms1500-qianfan-ocr-sft"
```

This writes:

- `data/sft/fch-cms1500/canonical/{train,validation}.jsonl`
- `data/sft/fch-cms1500/gemma/{train,validation}.jsonl`
- `data/sft/fch-cms1500/qianfan/{train,validation}.jsonl`
- `data/sft/fch-cms1500/claimbench_validation.jsonl`

It also uploads private Hugging Face datasets unless `--public` is passed.

Verify the generated validation split locally:

```bash
uv run python - <<'PY'
from claimbench.utils.jsonl import read_jsonl
rows = list(read_jsonl("data/sft/fch-cms1500/claimbench_validation.jsonl"))
print(len(rows), rows[0]["sample_id"], rows[0]["metadata"]["split"])
PY
```

Optional baseline before SFT:

```bash
CLAIMBENCH_MULTIMODAL_CONTENT_ORDER=image_first \
uv run python scripts/run_benchmark.py \
  --dataset-path data/sft/fch-cms1500/claimbench_validation.jsonl \
  --runs-suite fch-cms1500-base
```

## RunPod Pod Setup

For each training or inference run, create a separate pod:

1. Choose **Secure Cloud**.
2. Choose **A100 80GB** for SFT pods.
3. Use the official **PyTorch** template for SFT pods.
4. Use the **vLLM** template for inference pods when available; otherwise use
   the PyTorch template and install vLLM.
5. Attach a network volume at `/workspace`.
6. Use at least 80-100 GB container disk for SFT pods.
7. Expose TCP port `9080` for inference pods.
8. Add env vars: `HF_TOKEN`, `WANDB_API_KEY`, `WANDB_PROJECT`,
   `VLLM_API_KEY`, `HF_NAMESPACE`, `REPO_URL`, `HF_HUB_ENABLE_HF_TRANSFER=1`,
   `HF_HOME=/workspace/.cache/huggingface`, `WANDB_DIR=/workspace/wandb`.

Bootstrap every pod:

```bash
cd /workspace

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

git clone "$REPO_URL" claims-benchmark
cd /workspace/claims-benchmark
```

## Gemma 4 E4B-it SFT Pod

```bash
cd /workspace/claims-benchmark

uv venv /workspace/venvs/gemma-sft --python 3.11
source /workspace/venvs/gemma-sft/bin/activate
uv pip install -U pip wheel packaging ninja
uv pip install -e .
uv pip install -U "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
uv pip install --no-deps "transformers==5.5.0"
uv pip install -U datasets trl peft accelerate bitsandbytes wandb huggingface_hub pillow pymupdf orjson pyyaml hf_transfer

wandb login "$WANDB_API_KEY"

python scripts/train_gemma4_e4b_sft.py \
  --base-model unsloth/gemma-4-E4B-it \
  --dataset-id "$HF_NAMESPACE/fch-cms1500-gemma4-e4b-it-sft" \
  --output-dir /workspace/outputs/gemma4-e4b-cms1500 \
  --hub-adapter-id "$HF_NAMESPACE/gemma4-e4b-cms1500-lora" \
  --hub-merged-id "$HF_NAMESPACE/gemma4-e4b-cms1500-merged" \
  --lora-r 32 \
  --lora-alpha 64 \
  --learning-rate 1e-4 \
  --epochs 3 \
  --batch-size 2 \
  --grad-accum 16 \
  --bf16 \
  --wandb
```

Gemma outputs:

- local adapter/checkpoints: `/workspace/outputs/gemma4-e4b-cms1500`
- private adapter repo: `$HF_NAMESPACE/gemma4-e4b-cms1500-lora`
- private merged repo: `$HF_NAMESPACE/gemma4-e4b-cms1500-merged`
- W&B training curves under project `claimbench-sft`

## Qianfan-OCR SFT Pod

```bash
cd /workspace/claims-benchmark

uv venv /workspace/venvs/qianfan-sft --python 3.11
source /workspace/venvs/qianfan-sft/bin/activate
uv pip install -U pip wheel packaging ninja
uv pip install -e .
uv pip install -U datasets ms-swift wandb huggingface_hub hf_transfer
uv pip install -U flash-attn --no-build-isolation

wandb login "$WANDB_API_KEY"

HF_TOKEN="$HF_TOKEN" \
python scripts/materialize_sft_dataset.py \
  --dataset-id "$HF_NAMESPACE/fch-cms1500-qianfan-ocr-sft" \
  --output-dir /workspace/claims-benchmark/data/sft/fch-cms1500/qianfan

WANDB_PROJECT=claimbench-sft \
QIANFAN_HUB_ADAPTER_ID="$HF_NAMESPACE/qianfan-ocr-cms1500-lora" \
QIANFAN_HUB_MERGED_ID="$HF_NAMESPACE/qianfan-ocr-cms1500-merged" \
bash recipes/sft/qianfan_ocr_ms_swift.sh
```

Qianfan outputs:

- local adapter/checkpoints: `/workspace/outputs/qianfan-ocr-cms1500`
- local merged model: `/workspace/outputs/qianfan-ocr-cms1500-merged`
- private adapter repo: `$HF_NAMESPACE/qianfan-ocr-cms1500-lora`
- private merged repo: `$HF_NAMESPACE/qianfan-ocr-cms1500-merged`
- W&B training curves under project `claimbench-sft`

## Gemma Inference Pod

```bash
cd /workspace/claims-benchmark

if ! command -v vllm >/dev/null 2>&1; then
  uv venv /workspace/venvs/vllm-infer --python 3.11
  source /workspace/venvs/vllm-infer/bin/activate
  uv pip install -U vllm huggingface_hub hf_transfer
fi

hf download "$HF_NAMESPACE/gemma4-e4b-cms1500-lora" \
  --type model \
  --local-dir /workspace/adapters/gemma4-e4b-cms1500-lora

nohup vllm serve google/gemma-4-E4B-it \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "$VLLM_API_KEY" \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules fch_gemma4=/workspace/adapters/gemma4-e4b-cms1500-lora \
  --limit-mm-per-prompt '{"image":{"count":10,"width":2550,"height":3300}}' \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/gemma4-sft-vllm.log 2>&1 &
```

Smoke test:

```bash
curl -sS -H "Authorization: Bearer $VLLM_API_KEY" \
  http://127.0.0.1:9080/v1/models

tail -f /workspace/gemma4-sft-vllm.log
```

If adapter serving fails, use the merged model instead:

```bash
nohup vllm serve "$HF_NAMESPACE/gemma4-e4b-cms1500-merged" \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "$VLLM_API_KEY" \
  --limit-mm-per-prompt '{"image":{"count":10,"width":2550,"height":3300}}' \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/gemma4-sft-vllm.log 2>&1 &
```

## Qianfan-OCR Inference Pod

```bash
cd /workspace/claims-benchmark

if ! command -v vllm >/dev/null 2>&1; then
  uv venv /workspace/venvs/vllm-infer --python 3.11
  source /workspace/venvs/vllm-infer/bin/activate
  uv pip install -U vllm huggingface_hub hf_transfer
fi

hf download "$HF_NAMESPACE/qianfan-ocr-cms1500-lora" \
  --type model \
  --local-dir /workspace/adapters/qianfan-ocr-cms1500-lora

nohup vllm serve baidu/Qianfan-OCR \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "$VLLM_API_KEY" \
  --enable-lora \
  --max-lora-rank 32 \
  --lora-modules fch_qianfan=/workspace/adapters/qianfan-ocr-cms1500-lora \
  --limit-mm-per-prompt '{"image":{"count":10,"width":2550,"height":3300}}' \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/qianfan-sft-vllm.log 2>&1 &
```

If adapter serving fails, use the merged model instead:

```bash
nohup vllm serve "$HF_NAMESPACE/qianfan-ocr-cms1500-merged" \
  --trust-remote-code \
  --host 0.0.0.0 \
  --port 9080 \
  --api-key "$VLLM_API_KEY" \
  --limit-mm-per-prompt '{"image":{"count":10,"width":2550,"height":3300}}' \
  --generation-config vllm \
  --enable-request-id-headers \
  -O2 \
  > /workspace/qianfan-sft-vllm.log 2>&1 &
```

## ClaimBench Evaluation

Run this on your local machine from the repo where
`data/sft/fch-cms1500/claimbench_validation.jsonl` was generated:

```bash
CLAIMBENCH_RUNPOD_BASE_URL=http://<pod-ip>:<port>/v1 \
CLAIMBENCH_RUNPOD_API_KEY="$VLLM_API_KEY" \
CLAIMBENCH_VLLM_METRICS_URL=http://<pod-ip>:<port>/metrics \
CLAIMBENCH_MODEL_NAME=fch_gemma4 \
CLAIMBENCH_INFERENCE_BACKEND=openai_vllm \
CLAIMBENCH_MULTIMODAL_CONTENT_ORDER=image_first \
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true \
uv run python scripts/run_benchmark.py \
  --dataset-path data/sft/fch-cms1500/claimbench_validation.jsonl \
  --runs-suite fch-cms1500-sft
```

For Qianfan, change only the model name:

```bash
CLAIMBENCH_MODEL_NAME=fch_qianfan
```

Log completed ClaimBench scores to W&B:

```bash
uv pip install -U wandb
wandb login "$WANDB_API_KEY"

uv run python scripts/log_run_to_wandb.py \
  data/runs/fch-cms1500-sft/<run-folder> \
  --project claimbench-sft \
  --name gemma4-e4b-cms1500-eval
```

The W&B run will contain scalar ClaimBench quality, category, latency, and cost
metrics plus the full run directory as an artifact.
