from __future__ import annotations

from claimbench_sft.application.ports.sft_port import ExperimentTracker
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class WandbTracker(ExperimentTracker):
    name = "wandb"

    def report_to(self, spec: SftRunSpec) -> str:
        return "wandb"


class NoOpTracker(ExperimentTracker):
    name = "none"

    def report_to(self, spec: SftRunSpec) -> str:
        return "none"
