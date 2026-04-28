# RunPod SFT And Inference Commands

Use Secure Cloud A100 80GB pods. Attach a network volume at `/workspace` when you
want checkpoints and rendered images to survive pod deletion.

Set these variables before running the commands:

```bash
export HF_NAMESPACE="<your-hf-user-or-org>"
export HF_TOKEN="<your-hf-write-token>"
export WANDB_API_KEY="<your-wandb-api-key>"
export WANDB_PROJECT="claimbench-sft"
export WANDB_ENTITY="carbonteq"
export VLLM_API_KEY="<choose-a-vllm-api-key>"
export REPO_URL="<your-git-repo-url>"
export HF_HUB_ENABLE_HF_TRANSFER=1
export QIANFAN_HUB_PRIVATE=false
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
  --public \
  --max-shard-size 100MB \
  --gemma-repo-id "$HF_NAMESPACE/fch-cms1500-gemma4-e4b-it-sft" \
  --qianfan-repo-id "$HF_NAMESPACE/fch-cms1500-qianfan-ocr-sft"
```

If rendering has already completed and only the Hub upload failed, retry only
the upload step:

```bash
HF_TOKEN="$HF_TOKEN" \
uv run python scripts/build_sft_dataset.py \
  --skip-build \
  --push-to-hub \
  --public \
  --max-shard-size 100MB \
  --gemma-repo-id "$HF_NAMESPACE/fch-cms1500-gemma4-e4b-it-sft" \
  --qianfan-repo-id "$HF_NAMESPACE/fch-cms1500-qianfan-ocr-sft"
```

This writes:

- `data/sft/fch-cms1500/gemma/{train,validation}.jsonl`
- `data/sft/fch-cms1500/qianfan/{train,validation}.jsonl`

It uploads public Gemma and Qianfan Hugging Face datasets. Omit `--public`
only if you intentionally want private datasets.

Verify the generated SFT split locally:

```bash
uv run python - <<'PY'
from claimbench.utils.jsonl import read_jsonl
train = list(read_jsonl("data/sft/fch-cms1500/gemma/train.jsonl"))
validation = list(read_jsonl("data/sft/fch-cms1500/gemma/validation.jsonl"))
print(len(train), len(validation), validation[0]["sample_id"], validation[0]["split"])
PY
```

After upload finishes, verify that the public Hub datasets load and decode
their embedded images:

```bash
HF_TOKEN="$HF_TOKEN" uv run python - <<'PY'
import os
from datasets import load_dataset

for repo in [
    f"{os.environ['HF_NAMESPACE']}/fch-cms1500-gemma4-e4b-it-sft",
    f"{os.environ['HF_NAMESPACE']}/fch-cms1500-qianfan-ocr-sft",
]:
    ds = load_dataset(repo, token=os.environ["HF_TOKEN"])
    row = ds["train"][0]
    print(repo, {split: len(ds[split]) for split in ds})
    print(row["sample_id"], row["images"], type(row["image_001"]).__name__, row["image_001"].size)
PY
```

If either dataset repo already existed as private, explicitly make it public
after the upload:

```bash
HF_TOKEN="$HF_TOKEN" uv run python - <<'PY'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
for repo_type, repo_id in [
    ("dataset", f"{os.environ['HF_NAMESPACE']}/fch-cms1500-gemma4-e4b-it-sft"),
    ("dataset", f"{os.environ['HF_NAMESPACE']}/fch-cms1500-qianfan-ocr-sft"),
]:
    api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=False)
    info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
    print(repo_type, repo_id, "private=", info.private)
PY
```

Expected visibility output:

```text
dataset <namespace>/fch-cms1500-gemma4-e4b-it-sft private= False
dataset <namespace>/fch-cms1500-qianfan-ocr-sft private= False
```

Optional baseline before SFT, using the existing benchmark samples:

```bash
CLAIMBENCH_MULTIMODAL_CONTENT_ORDER=image_first \
uv run python scripts/run_benchmark.py \
  --sample sample-b \
  --runs-suite sample-b-base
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
   `WANDB_ENTITY=carbonteq`, `VLLM_API_KEY`, `HF_NAMESPACE`, `REPO_URL`,
   `HF_HUB_ENABLE_HF_TRANSFER=1`, `HF_HOME=/workspace/.cache/huggingface`,
   `WANDB_DIR=/workspace/wandb`.

Bootstrap every pod:

```bash
cd /workspace

if ! command -v uv >/dev/null 2>&1; then
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH="$HOME/.local/bin:$PATH"
fi

git clone "$REPO_URL" claims-benchmark
cd /workspace/claims-benchmark
mkdir -p "${WANDB_DIR:-/workspace/wandb}"
```

## Gemma 4 E4B-it SFT Pod

```bash
cd /workspace/claims-benchmark

export UV_LINK_MODE=copy
export HF_HUB_ENABLE_HF_TRANSFER=1
export XDG_CACHE_HOME=/workspace/.cache
export TORCHINDUCTOR_CACHE_DIR=/workspace/.cache/torchinductor
export TRITON_CACHE_DIR=/workspace/.cache/triton
mkdir -p /workspace/.cache/torchinductor /workspace/.cache/triton

uv venv /workspace/venvs/gemma-sft --python 3.11
source /workspace/venvs/gemma-sft/bin/activate
uv pip install -U pip wheel packaging ninja
uv pip install -e .
uv pip install -U "unsloth[colab-new] @ git+https://github.com/unslothai/unsloth.git"
uv pip install --no-deps "transformers==5.5.0"
uv pip install wandb huggingface_hub pillow pymupdf orjson pyyaml hf_transfer
uv pip install --force-reinstall --index-url https://download.pytorch.org/whl/cu130 \
  "torch==2.10.0" \
  "torchvision==0.25.0" \
  "torchaudio==2.10.0"
uv pip install --force-reinstall --no-deps "bitsandbytes==0.49.2"

export LD_LIBRARY_PATH="$(python - <<'PY'
import pathlib
import site

paths = []
for base in site.getsitepackages():
    nvidia_dir = pathlib.Path(base) / "nvidia"
    if nvidia_dir.exists():
        paths.extend(str(path) for path in nvidia_dir.glob("*/lib") if path.is_dir())

print(":".join(paths))
PY
):${LD_LIBRARY_PATH:-}"

python - <<'PY'
import torch
import torchvision
import bitsandbytes as bnb

print("torch", torch.__version__, "cuda", torch.version.cuda, "available", torch.cuda.is_available())
print("torchvision", torchvision.__version__)
print("bitsandbytes", bnb.__version__)
PY

python - <<'PY'
import transformers
import trl
import peft
import accelerate

print("transformers", transformers.__version__)
print("trl", trl.__version__)
print("peft", peft.__version__)
print("accelerate", accelerate.__version__)
PY

hf auth login --token "$HF_TOKEN"
hf auth whoami
wandb login "$WANDB_API_KEY"

WANDB_PROJECT="${WANDB_PROJECT:-claimbench-sft}" \
WANDB_ENTITY="${WANDB_ENTITY:-carbonteq}" \
WANDB_NAME=gemma4-e4b-cms1500-sft \
WANDB_RUN_GROUP=fch-cms1500-sft \
python scripts/train_gemma4_e4b_sft.py \
  --base-model unsloth/gemma-4-E4B-it \
  --dataset-id "$HF_NAMESPACE/fch-cms1500-gemma4-e4b-it-sft" \
  --output-dir /workspace/outputs/gemma4-e4b-cms1500 \
  --hub-adapter-id "$HF_NAMESPACE/gemma4-e4b-cms1500-lora" \
  --hub-merged-id "$HF_NAMESPACE/gemma4-e4b-cms1500-merged" \
  --lora-r 32 \
  --lora-alpha 64 \
  --lora-dropout 0 \
  --learning-rate 1e-4 \
  --epochs 3 \
  --batch-size 4 \
  --eval-batch-size 2 \
  --grad-accum 8 \
  --optim adamw_torch_fused \
  --dataloader-num-workers 0 \
  --bf16 \
  --tf32 \
  --no-private \
  --run-name gemma4-e4b-cms1500-sft \
  --wandb
```

Gemma outputs:

- local adapter/checkpoints: `/workspace/outputs/gemma4-e4b-cms1500`
- public adapter repo: `$HF_NAMESPACE/gemma4-e4b-cms1500-lora`
- public merged repo: `$HF_NAMESPACE/gemma4-e4b-cms1500-merged`
- W&B training curves under project `claimbench-sft`

## Qianfan-OCR SFT Pod

```bash
cd /workspace/claims-benchmark
mkdir -p "${WANDB_DIR:-/workspace/wandb}"

uv venv /workspace/venvs/qianfan-sft --python 3.11
source /workspace/venvs/qianfan-sft/bin/activate
uv pip install -U pip wheel packaging ninja
uv pip install -e .
uv pip install -U datasets ms-swift wandb huggingface_hub hf_transfer
uv pip install -U flash-attn --no-build-isolation

hf auth login --token "$HF_TOKEN"
hf auth whoami
wandb login "$WANDB_API_KEY"

HF_TOKEN="$HF_TOKEN" \
python scripts/materialize_sft_dataset.py \
  --dataset-id "$HF_NAMESPACE/fch-cms1500-qianfan-ocr-sft" \
  --output-dir /workspace/claims-benchmark/data/sft/fch-cms1500/qianfan

WANDB_PROJECT="${WANDB_PROJECT:-claimbench-sft}" \
WANDB_ENTITY="${WANDB_ENTITY:-carbonteq}" \
WANDB_NAME=qianfan-ocr-cms1500-sft \
WANDB_RUN_GROUP=fch-cms1500-sft \
QIANFAN_HUB_PRIVATE=false \
QIANFAN_HUB_ADAPTER_ID="$HF_NAMESPACE/qianfan-ocr-cms1500-lora" \
QIANFAN_HUB_MERGED_ID="$HF_NAMESPACE/qianfan-ocr-cms1500-merged" \
bash recipes/sft/qianfan_ocr_ms_swift.sh
```

Qianfan outputs:

- local adapter/checkpoints: `/workspace/outputs/qianfan-ocr-cms1500`
- local merged model: `/workspace/outputs/qianfan-ocr-cms1500-merged`
- public adapter repo: `$HF_NAMESPACE/qianfan-ocr-cms1500-lora`
- public merged repo: `$HF_NAMESPACE/qianfan-ocr-cms1500-merged`
- W&B training curves under project `claimbench-sft`

After Gemma or Qianfan training finishes, verify the model repos are public.
Run this from a pod or your local machine after the model repos exist:

```bash
HF_TOKEN="$HF_TOKEN" uv run python - <<'PY'
import os
from huggingface_hub import HfApi

api = HfApi(token=os.environ["HF_TOKEN"])
for repo_type, repo_id in [
    ("model", f"{os.environ['HF_NAMESPACE']}/gemma4-e4b-cms1500-lora"),
    ("model", f"{os.environ['HF_NAMESPACE']}/gemma4-e4b-cms1500-merged"),
    ("model", f"{os.environ['HF_NAMESPACE']}/qianfan-ocr-cms1500-lora"),
    ("model", f"{os.environ['HF_NAMESPACE']}/qianfan-ocr-cms1500-merged"),
]:
    try:
        api.update_repo_settings(repo_id=repo_id, repo_type=repo_type, private=False)
        info = api.repo_info(repo_id=repo_id, repo_type=repo_type)
        print(repo_type, repo_id, "private=", info.private)
    except Exception as exc:
        print(repo_type, repo_id, "not checked:", exc)
PY
```

Expected visibility for repos that already exist:

```text
model <namespace>/gemma4-e4b-cms1500-lora private= False
model <namespace>/gemma4-e4b-cms1500-merged private= False
model <namespace>/qianfan-ocr-cms1500-lora private= False
model <namespace>/qianfan-ocr-cms1500-merged private= False
```

## Gemma Inference Pod

```bash
cd /workspace/claims-benchmark

uv venv /workspace/venvs/vllm-infer --python 3.11
source /workspace/venvs/vllm-infer/bin/activate
uv pip install -U "vllm>=0.19.0" "transformers>=5.5.0" huggingface_hub hf_transfer
vllm --version

hf auth login --token "$HF_TOKEN"
hf auth whoami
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

uv venv /workspace/venvs/vllm-infer --python 3.11
source /workspace/venvs/vllm-infer/bin/activate
uv pip install -U "vllm>=0.19.0" "transformers>=5.5.0" huggingface_hub hf_transfer
vllm --version

hf auth login --token "$HF_TOKEN"
hf auth whoami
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

Run this on your local machine using the same named samples used for baseline
benchmarking. Start with a one-document smoke test:

```bash
CLAIMBENCH_RUNPOD_BASE_URL=http://<pod-ip>:<port>/v1 \
CLAIMBENCH_RUNPOD_API_KEY="$VLLM_API_KEY" \
CLAIMBENCH_VLLM_METRICS_URL=http://<pod-ip>:<port>/metrics \
CLAIMBENCH_MODEL_NAME=fch_gemma4 \
CLAIMBENCH_INFERENCE_BACKEND=openai_vllm \
CLAIMBENCH_MULTIMODAL_CONTENT_ORDER=image_first \
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true \
uv run python scripts/run_benchmark.py \
  --sample sample-b \
  --runs-suite sample-b-sft \
  --limit 1
```

Then run the full benchmark:

```bash
CLAIMBENCH_RUNPOD_BASE_URL=http://<pod-ip>:<port>/v1 \
CLAIMBENCH_RUNPOD_API_KEY="$VLLM_API_KEY" \
CLAIMBENCH_VLLM_METRICS_URL=http://<pod-ip>:<port>/metrics \
CLAIMBENCH_MODEL_NAME=fch_gemma4 \
CLAIMBENCH_INFERENCE_BACKEND=openai_vllm \
CLAIMBENCH_MULTIMODAL_CONTENT_ORDER=image_first \
CLAIMBENCH_USE_VLLM_JSON_GUARDRAIL=true \
uv run python scripts/run_benchmark.py \
  --sample sample-b \
  --runs-suite sample-b-sft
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
  "$(ls -td data/runs/sample-b-sft/fch-gemma4_sample-b_* | head -1)" \
  --project claimbench-sft \
  --entity "$WANDB_ENTITY" \
  --name gemma4-e4b-cms1500-eval
```

The W&B run will contain scalar ClaimBench quality, category, latency, and cost
metrics plus the full run directory as an artifact.
