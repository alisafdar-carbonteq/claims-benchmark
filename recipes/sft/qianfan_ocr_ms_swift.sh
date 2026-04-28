#!/usr/bin/env bash
set -euo pipefail

: "${WANDB_PROJECT:=claimbench-sft}"
: "${QIANFAN_MODEL:=baidu/Qianfan-OCR}"
: "${QIANFAN_TRAIN_DATA:=/workspace/claims-benchmark/data/sft/fch-cms1500/qianfan/train.jsonl}"
: "${QIANFAN_VAL_DATA:=/workspace/claims-benchmark/data/sft/fch-cms1500/qianfan/validation.jsonl}"
: "${QIANFAN_OUTPUT_DIR:=/workspace/outputs/qianfan-ocr-cms1500}"
: "${QIANFAN_MERGED_DIR:=/workspace/outputs/qianfan-ocr-cms1500-merged}"
: "${QIANFAN_HUB_PRIVATE:=false}"

QIANFAN_HUB_VISIBILITY_ARGS=()
if [[ "${QIANFAN_HUB_PRIVATE}" == "true" ]]; then
  QIANFAN_HUB_VISIBILITY_ARGS=(--private)
fi

QIANFAN_SWIFT_HF_ARGS=(--use_hf true)
if [[ -n "${HF_TOKEN:-}" ]]; then
  QIANFAN_SWIFT_HF_ARGS+=(--hub_token "${HF_TOKEN}")
fi

swift sft \
  "${QIANFAN_SWIFT_HF_ARGS[@]}" \
  --model "${QIANFAN_MODEL}" \
  --model_type internvl3_5 \
  --dataset "${QIANFAN_TRAIN_DATA}" \
  --val_dataset "${QIANFAN_VAL_DATA}" \
  --train_type lora \
  --target_modules all-linear \
  --freeze_vit true \
  --freeze_aligner true \
  --freeze_llm false \
  --torch_dtype bfloat16 \
  --attn_impl flash_attn \
  --gradient_checkpointing true \
  --num_train_epochs 3 \
  --per_device_train_batch_size 2 \
  --per_device_eval_batch_size 1 \
  --gradient_accumulation_steps 16 \
  --learning_rate 1e-4 \
  --warmup_ratio 0.03 \
  --lr_scheduler_type cosine \
  --max_length 8192 \
  --save_steps 100 \
  --eval_steps 100 \
  --save_total_limit 3 \
  --logging_steps 5 \
  --report_to tensorboard wandb \
  --output_dir "${QIANFAN_OUTPUT_DIR}"

if [[ -n "${QIANFAN_HUB_ADAPTER_ID:-}" || -n "${QIANFAN_HUB_MERGED_ID:-}" ]]; then
  QIANFAN_ADAPTER_DIR="${QIANFAN_ADAPTER_DIR:-$(find "${QIANFAN_OUTPUT_DIR}" -type f -name adapter_config.json -printf '%h\n' | sort | tail -n 1)}"
  if [[ -z "${QIANFAN_ADAPTER_DIR}" ]]; then
    echo "Could not find adapter_config.json under ${QIANFAN_OUTPUT_DIR}" >&2
    exit 1
  fi
fi

if [[ -n "${QIANFAN_HUB_ADAPTER_ID:-}" ]]; then
  hf repos create "${QIANFAN_HUB_ADAPTER_ID}" --type model --exist-ok "${QIANFAN_HUB_VISIBILITY_ARGS[@]}"
  hf upload "${QIANFAN_HUB_ADAPTER_ID}" "${QIANFAN_ADAPTER_DIR}" --type model "${QIANFAN_HUB_VISIBILITY_ARGS[@]}"
fi

if [[ -n "${QIANFAN_HUB_MERGED_ID:-}" ]]; then
  swift export \
    "${QIANFAN_SWIFT_HF_ARGS[@]}" \
    --model "${QIANFAN_MODEL}" \
    --adapters "${QIANFAN_ADAPTER_DIR}" \
    --merge_lora true \
    --output_dir "${QIANFAN_MERGED_DIR}"
  hf repos create "${QIANFAN_HUB_MERGED_ID}" --type model --exist-ok "${QIANFAN_HUB_VISIBILITY_ARGS[@]}"
  hf upload "${QIANFAN_HUB_MERGED_ID}" "${QIANFAN_MERGED_DIR}" --type model "${QIANFAN_HUB_VISIBILITY_ARGS[@]}"
fi
