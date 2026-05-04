from __future__ import annotations

from typing import Any

from claimbench_sft.application.ports.sft_port import FineTuneStrategy
from claimbench_sft.application.dto.sft_run_spec import FineTuneSpec, SftRunSpec


class LoraFineTuneStrategy(FineTuneStrategy):
    name = "lora"

    def unsloth_kwargs(self, spec: SftRunSpec) -> dict[str, Any]:
        fine_tune: FineTuneSpec = spec.fine_tune
        return {
            "r": fine_tune.r or 32,
            "lora_alpha": fine_tune.alpha or 64,
            "lora_dropout": fine_tune.dropout,
            "bias": "none",
            "random_state": spec.run.seed,
            "target_modules": fine_tune.target_modules or "all-linear",
        }


class FullFineTuneStrategy(FineTuneStrategy):
    name = "full"

    def unsloth_kwargs(self, spec: SftRunSpec) -> dict[str, Any]:
        raise NotImplementedError("Full SFT for Unsloth vision models is not implemented yet.")
