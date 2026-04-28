from __future__ import annotations

import argparse
from io import BytesIO
import os
from pathlib import Path
import re
from typing import Any


def main() -> None:
    args = parse_args()
    train_dataset, eval_dataset = load_gemma_datasets(args.dataset_id)

    from unsloth import FastVisionModel
    from unsloth.trainer import UnslothVisionDataCollator
    import torch
    from trl import SFTConfig, SFTTrainer

    model, processor = FastVisionModel.from_pretrained(
        args.base_model,
        max_seq_length=args.max_length,
        load_in_4bit=args.load_in_4bit,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=args.finetune_vision_layers,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        bias="none",
        random_state=args.seed,
        target_modules="all-linear",
    )
    FastVisionModel.for_training(model)

    data_collator = UnslothVisionDataCollator(
        model,
        processor,
        resize=args.resize,
        train_on_responses_only=True,
        instruction_part=args.instruction_part,
        response_part=args.response_part,
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=processor,
        data_collator=data_collator,
        args=SFTConfig(
            output_dir=args.output_dir,
            num_train_epochs=args.epochs,
            per_device_train_batch_size=args.batch_size,
            per_device_eval_batch_size=args.eval_batch_size,
            gradient_accumulation_steps=args.grad_accum,
            learning_rate=args.learning_rate,
            warmup_ratio=args.warmup_ratio,
            lr_scheduler_type=args.lr_scheduler_type,
            max_grad_norm=args.max_grad_norm,
            weight_decay=args.weight_decay,
            optim=args.optim,
            logging_steps=args.logging_steps,
            save_steps=args.save_steps,
            eval_steps=args.eval_steps,
            save_strategy="steps",
            eval_strategy="steps",
            save_total_limit=args.save_total_limit,
            seed=args.seed,
            bf16=args.bf16,
            fp16=args.fp16,
            tf32=args.tf32,
            report_to="wandb" if args.wandb else "none",
            run_name=args.run_name or None,
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=args.max_length,
            dataloader_num_workers=args.dataloader_num_workers,
            dataloader_pin_memory=args.dataloader_pin_memory,
            dataloader_persistent_workers=(
                args.dataloader_persistent_workers and args.dataloader_num_workers > 0
            ),
            dataloader_prefetch_factor=(
                args.dataloader_prefetch_factor if args.dataloader_num_workers > 0 else None
            ),
        ),
    )
    trainer.train()
    trainer.save_model(args.output_dir)
    processor.save_pretrained(args.output_dir)

    if args.hub_adapter_id:
        model.push_to_hub(args.hub_adapter_id, private=args.private)
        processor.push_to_hub(args.hub_adapter_id, private=args.private)

    if args.hub_merged_id:
        merged_dir = Path(args.output_dir) / "merged_16bit"
        if hasattr(model, "save_pretrained_merged"):
            model.save_pretrained_merged(
                str(merged_dir),
                processor,
                save_method="merged_16bit",
            )
            if hasattr(model, "push_to_hub_merged"):
                model.push_to_hub_merged(
                    args.hub_merged_id,
                    processor,
                    save_method="merged_16bit",
                    private=args.private,
                )
        else:
            raise RuntimeError(
                "This Unsloth model object does not expose save_pretrained_merged; "
                "push the adapter or merge manually with PEFT."
            )

    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune Gemma 4 E4B-it on FCH CMS-1500.")
    parser.add_argument("--base-model", default="unsloth/gemma-4-E4B-it")
    parser.add_argument("--dataset-id", required=True, help="HF dataset ID or local Gemma JSONL directory.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--hub-adapter-id", default="")
    parser.add_argument("--hub-merged-id", default="")
    parser.add_argument("--private", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--load-in-4bit", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--finetune-vision-layers", action="store_true", default=False)
    parser.add_argument("--lora-r", type=int, default=32)
    parser.add_argument("--lora-alpha", type=int, default=64)
    parser.add_argument("--lora-dropout", type=float, default=0.0)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--epochs", type=float, default=3)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--eval-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=16)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--lr-scheduler-type", default="cosine")
    parser.add_argument("--max-grad-norm", type=float, default=0.3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--optim", default="adamw_torch_fused")
    parser.add_argument("--logging-steps", type=int, default=5)
    parser.add_argument("--save-steps", type=int, default=100)
    parser.add_argument("--eval-steps", type=int, default=100)
    parser.add_argument("--save-total-limit", type=int, default=3)
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--bf16", action="store_true", default=False)
    parser.add_argument("--fp16", action="store_true", default=False)
    parser.add_argument("--tf32", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--wandb", action="store_true", default=False)
    parser.add_argument("--run-name", default="")
    parser.add_argument("--max-length", type=int, default=8192)
    parser.add_argument("--resize", default="max")
    parser.add_argument("--dataloader-num-workers", type=int, default=0)
    parser.add_argument("--dataloader-prefetch-factor", type=int, default=2)
    parser.add_argument(
        "--dataloader-pin-memory",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--dataloader-persistent-workers",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--instruction-part", default="<|turn>user\n")
    parser.add_argument("--response-part", default="<|turn>model\n")
    return parser.parse_args()


def load_gemma_datasets(dataset_id: str) -> tuple[Any, Any]:
    from datasets import load_dataset

    path = Path(dataset_id)
    if path.exists():
        if path.is_dir():
            data_files = {
                "train": str(path / "train.jsonl"),
                "validation": str(path / "validation.jsonl"),
            }
        else:
            data_files = {"train": str(path)}
        raw = load_dataset("json", data_files=data_files)
    else:
        raw = load_dataset(dataset_id, token=os.environ.get("HF_TOKEN") or None)

    train = GemmaConversationDataset(raw["train"])
    validation_split = raw.get("validation")
    if validation_split is None:
        raise ValueError("Gemma SFT dataset must contain a validation split.")
    return train, GemmaConversationDataset(validation_split)


class GemmaConversationDataset:
    def __init__(self, dataset: Any) -> None:
        self.dataset = dataset

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> dict[str, Any]:
        example = self.dataset[index]
        if "prompt" in example and "target_json" in example:
            images = _example_images(example)
            return {
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            *[{"type": "image", "image": image} for image in images],
                            {"type": "text", "text": example["prompt"]},
                        ],
                    },
                    {
                        "role": "assistant",
                        "content": [{"type": "text", "text": example["target_json"]}],
                    },
                ]
            }
        if "messages" in example:
            return {"messages": example["messages"]}
        raise ValueError("Gemma SFT rows must contain prompt/target_json or messages.")


def _example_images(example: dict[str, Any]) -> list[Any]:
    hub_images = [
        _coerce_image(example[column])
        for column in sorted(example)
        if _is_hub_image_column(column) and example.get(column) is not None
    ]
    if hub_images:
        return hub_images

    images = example.get("images")
    if images:
        return [_coerce_image(image) for image in images]

    image_paths = example.get("image_paths") or []
    return [_coerce_image(path) for path in image_paths]


def _coerce_image(value: Any) -> Any:
    if isinstance(value, str):
        from PIL import Image

        return Image.open(value).convert("RGB")
    if isinstance(value, dict) and "path" in value and value["path"]:
        from PIL import Image

        return Image.open(value["path"]).convert("RGB")
    if isinstance(value, dict) and value.get("bytes"):
        from PIL import Image

        return Image.open(BytesIO(value["bytes"])).convert("RGB")
    return value


def _is_hub_image_column(value: str) -> bool:
    return re.fullmatch(r"image_\d{3}", value) is not None


if __name__ == "__main__":
    main()
