from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen

import yaml

from claimbench_sft.application.dto.sft_run_spec import SftRunSpec
from claimbench_sft.application.ports.sft_port import SftSpecSource, SftSpecWriter


class DefaultSftSpecSource(SftSpecSource):
    name = "default"

    def load(self, uri: str | Path) -> SftRunSpec:
        value = str(uri)
        if value.startswith("file://"):
            return SftRunSpec.from_yaml(value.removeprefix("file://"))
        if value.startswith("hf://"):
            from huggingface_hub import hf_hub_download

            parts = value.removeprefix("hf://").split("/", maxsplit=2)
            if len(parts) != 3:
                raise ValueError("HF spec URI must look like hf://org/repo/path.yaml")
            local_path = hf_hub_download(
                repo_id=f"{parts[0]}/{parts[1]}",
                filename=parts[2],
                repo_type="dataset",
            )
            return SftRunSpec.from_yaml(local_path)
        if value.startswith(("http://", "https://")):
            with urlopen(value, timeout=30) as response:
                text = response.read().decode("utf-8")
            return SftRunSpec.from_yaml_text(text, source=value)
        return SftRunSpec.from_yaml(value)


class YamlSftSpecWriter(SftSpecWriter):
    name = "yaml"

    def write(self, path: Path, spec: SftRunSpec) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(yaml.safe_dump(spec.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
        return path
