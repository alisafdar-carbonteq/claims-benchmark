from __future__ import annotations

from pathlib import Path
from typing import Any

from claimbench_sft.application.ports.sft_port import (
    SftExecutionContext,
    TrainingPlan,
    TrainingPlatform,
    TrainingResult,
)
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class UnslothVisionTrlPlatform(TrainingPlatform):
    name = "unsloth_vision_trl"

    def config_model(self) -> None:
        return None

    def validate(self, spec: SftRunSpec, context: SftExecutionContext) -> None:
        if spec.fine_tune.method == "full":
            raise NotImplementedError("Full SFT is not implemented for Unsloth vision TRL.")

    def dry_run(self, spec: SftRunSpec, context: SftExecutionContext) -> TrainingPlan:
        training = spec.platform.training
        return TrainingPlan(
            platform=self.name,
            model=spec.model.id,
            dataset_manifest=spec.dataset.manifest,
            formatter=spec.formatter.name,
            output_dir=spec.run.output_dir,
            fine_tune=spec.fine_tune.model_dump(mode="json"),
            details={
                "trainer_args": self._training_args(
                    spec,
                    report_to=context.tracker.report_to(spec),
                ),
                "publishing": spec.publishing.model_dump(mode="json"),
                "epochs": training.get("epochs", 3),
            },
        )

    def train(
        self,
        spec: SftRunSpec,
        train_dataset: Any,
        eval_dataset: Any,
        context: SftExecutionContext,
    ) -> TrainingResult:
        from unsloth import FastVisionModel
        from unsloth.trainer import UnslothVisionDataCollator
        import torch
        from trl import SFTConfig, SFTTrainer

        model, processor = FastVisionModel.from_pretrained(
            spec.model.id,
            max_seq_length=spec.model.max_length,
            load_in_4bit=spec.model.load_in_4bit,
            use_gradient_checkpointing="unsloth",
        )

        if spec.fine_tune.method == "lora":
            lora_kwargs = context.fine_tune_strategy.unsloth_kwargs(spec)
            model = FastVisionModel.get_peft_model(
                model,
                finetune_vision_layers=spec.model.finetune_vision_layers,
                finetune_language_layers=True,
                finetune_attention_modules=True,
                finetune_mlp_modules=True,
                **lora_kwargs,
            )
        elif spec.fine_tune.method == "full":
            raise NotImplementedError("Full SFT is not implemented for Unsloth vision TRL.")

        FastVisionModel.for_training(model)
        loss = spec.platform.response_only_loss
        data_collator = UnslothVisionDataCollator(
            model,
            processor,
            resize=spec.platform.training.get("resize", "max"),
            train_on_responses_only=loss.enabled,
            instruction_part=loss.instruction_part,
            response_part=loss.response_part,
        )
        output_dir = Path(spec.run.output_dir)
        trainer = SFTTrainer(
            model=model,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            processing_class=processor,
            data_collator=data_collator,
            args=SFTConfig(
                **self._training_args(spec, report_to=context.tracker.report_to(spec)),
            ),
        )
        trainer.train()
        trainer.save_model(str(output_dir))
        processor.save_pretrained(str(output_dir))

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return TrainingResult(output_dir=output_dir, model=model, processor=processor)

    def _training_args(self, spec: SftRunSpec, *, report_to: str) -> dict[str, Any]:
        training = spec.platform.training
        return {
            "output_dir": spec.run.output_dir,
            "num_train_epochs": training.get("epochs", 3),
            "per_device_train_batch_size": training.get("per_device_train_batch_size", 2),
            "per_device_eval_batch_size": training.get("per_device_eval_batch_size", 1),
            "gradient_accumulation_steps": training.get("gradient_accumulation_steps", 16),
            "learning_rate": training.get("learning_rate", 1e-4),
            "warmup_ratio": training.get("warmup_ratio", 0.03),
            "lr_scheduler_type": training.get("lr_scheduler_type", "cosine"),
            "max_grad_norm": training.get("max_grad_norm", 0.3),
            "weight_decay": training.get("weight_decay", 0.01),
            "optim": training.get("optim", "adamw_torch_fused"),
            "logging_steps": training.get("logging_steps", 5),
            "save_steps": training.get("save_steps", 100),
            "eval_steps": training.get("eval_steps", 100),
            "save_strategy": "steps",
            "eval_strategy": "steps",
            "save_total_limit": training.get("save_total_limit", 3),
            "seed": spec.run.seed,
            "bf16": bool(training.get("bf16", spec.model.dtype == "bf16")),
            "fp16": bool(training.get("fp16", spec.model.dtype == "fp16")),
            "tf32": bool(training.get("tf32", True)),
            "report_to": report_to,
            "run_name": spec.run.name,
            "remove_unused_columns": False,
            "dataset_text_field": "",
            "dataset_kwargs": {"skip_prepare_dataset": True},
            "max_length": spec.model.max_length,
            "dataloader_num_workers": training.get("dataloader_num_workers", 0),
            "dataloader_pin_memory": training.get("dataloader_pin_memory", True),
            "dataloader_persistent_workers": (
                training.get("dataloader_persistent_workers", True)
                and training.get("dataloader_num_workers", 0) > 0
            ),
            "dataloader_prefetch_factor": (
                training.get("dataloader_prefetch_factor", 2)
                if training.get("dataloader_num_workers", 0) > 0
                else None
            ),
        }
