from __future__ import annotations

from pathlib import Path
import subprocess
from typing import Any

from claimbench_sft.application.ports.sft_port import (
    SftExecutionContext,
    TrainingPlan,
    TrainingPlatform,
    TrainingResult,
)
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class MsSwiftPlatform(TrainingPlatform):
    name = "ms_swift"

    def __init__(self, command_runner: Any | None = None) -> None:
        self.command_runner = command_runner or subprocess.run

    def config_model(self) -> None:
        return None

    def validate(self, spec: SftRunSpec, context: SftExecutionContext) -> None:
        return None

    def dry_run(self, spec: SftRunSpec, context: SftExecutionContext) -> TrainingPlan:
        return TrainingPlan(
            platform=self.name,
            model=spec.model.id,
            dataset_manifest=spec.dataset.manifest,
            formatter=spec.formatter.name,
            output_dir=spec.run.output_dir,
            fine_tune=spec.fine_tune.model_dump(mode="json"),
            details={"command": self.build_command(spec)},
        )

    def build_command(self, spec: SftRunSpec) -> list[str]:
        training = spec.platform.training
        command = [
            "swift",
            "sft",
            "--use_hf",
            "true",
            "--model",
            spec.model.id,
            "--dataset",
            f"{spec.dataset.train_split}.jsonl",
            "--val_dataset",
            f"{spec.dataset.validation_split}.jsonl",
            "--train_type",
            spec.fine_tune.method,
            "--target_modules",
            str(spec.fine_tune.target_modules or "all-linear"),
            "--torch_dtype",
            "bfloat16" if spec.model.dtype == "bf16" else spec.model.dtype,
            "--num_train_epochs",
            str(training.get("epochs", 3)),
            "--per_device_train_batch_size",
            str(training.get("per_device_train_batch_size", 2)),
            "--per_device_eval_batch_size",
            str(training.get("per_device_eval_batch_size", 1)),
            "--gradient_accumulation_steps",
            str(training.get("gradient_accumulation_steps", 16)),
            "--learning_rate",
            str(training.get("learning_rate", 1e-4)),
            "--warmup_ratio",
            str(training.get("warmup_ratio", 0.03)),
            "--lr_scheduler_type",
            str(training.get("lr_scheduler_type", "cosine")),
            "--max_length",
            str(spec.model.max_length),
            "--save_steps",
            str(training.get("save_steps", 100)),
            "--eval_steps",
            str(training.get("eval_steps", 100)),
            "--save_total_limit",
            str(training.get("save_total_limit", 3)),
            "--logging_steps",
            str(training.get("logging_steps", 5)),
            "--output_dir",
            spec.run.output_dir,
        ]
        if spec.tracking.name == "wandb":
            command.extend(["--report_to", "tensorboard", "wandb"])
        return command

    def train(
        self,
        spec: SftRunSpec,
        train_dataset: Any,
        eval_dataset: Any,
        context: SftExecutionContext,
    ) -> TrainingResult:
        command = self.build_command(spec)
        self.command_runner(command, check=True)
        return TrainingResult(output_dir=Path(spec.run.output_dir))
