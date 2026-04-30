from __future__ import annotations

from claimbench_sft.application.ports.sft_port import ModelPublisher, TrainingResult
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class HuggingFaceModelPublisher(ModelPublisher):
    name = "hf_hub"

    def publish(self, result: TrainingResult, spec: SftRunSpec) -> list[str]:
        model = result.model
        processor = result.processor
        output_dir = result.output_dir
        repos: list[str] = []
        if spec.publishing.adapter_repo:
            repo_id = spec.publishing.adapter_repo.removeprefix("hf://")
            model.push_to_hub(repo_id, private=spec.publishing.private)
            processor.push_to_hub(repo_id, private=spec.publishing.private)
            repos.append(spec.publishing.adapter_repo)

        if spec.publishing.merged_repo:
            repo_id = spec.publishing.merged_repo.removeprefix("hf://")
            merged_dir = output_dir / "merged_16bit"
            if not hasattr(model, "save_pretrained_merged"):
                raise RuntimeError("Model object does not expose save_pretrained_merged.")
            model.save_pretrained_merged(str(merged_dir), processor, save_method="merged_16bit")
            if hasattr(model, "push_to_hub_merged"):
                model.push_to_hub_merged(
                    repo_id,
                    processor,
                    save_method="merged_16bit",
                    private=spec.publishing.private,
                )
            repos.append(spec.publishing.merged_repo)
        return repos


class NoOpModelPublisher(ModelPublisher):
    name = "none"

    def publish(self, result: TrainingResult, spec: SftRunSpec) -> list[str]:
        return []
