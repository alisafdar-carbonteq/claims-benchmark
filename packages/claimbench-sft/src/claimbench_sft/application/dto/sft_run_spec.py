from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field
import yaml


class RunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    seed: int = 3407
    output_dir: str


class DatasetSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    manifest: str
    train_split: str = "train"
    validation_split: str = "validation"


class ModelSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    id: str
    profile: str
    dtype: str = "bf16"
    max_length: int = 8192
    load_in_4bit: bool = False
    finetune_vision_layers: bool = False


class FormatterSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str


class FineTuneSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    method: Literal["lora", "full"]
    r: int | None = None
    alpha: int | None = None
    dropout: float = 0.0
    target_modules: str | list[str] | None = None


class ResponseOnlyLossSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    enabled: bool = False
    instruction_part: str = ""
    response_part: str = ""


class PlatformSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str
    trainer: str | None = None
    response_only_loss: ResponseOnlyLossSpec = Field(default_factory=ResponseOnlyLossSpec)
    training: dict[str, Any] = Field(default_factory=dict)


class TrackingSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "none"
    project: str | None = None
    entity: str | None = None


class PublishingSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    name: str = "none"
    adapter_repo: str | None = None
    merged_repo: str | None = None
    private: bool = True


class ContainerSpec(BaseModel):
    model_config = ConfigDict(extra="allow")

    profile: str
    image: str
    workspace: str = "/workspace"


class SftRunSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    run: RunSpec
    dataset: DatasetSpec
    model: ModelSpec
    formatter: FormatterSpec
    fine_tune: FineTuneSpec
    platform: PlatformSpec
    tracking: TrackingSpec = Field(default_factory=TrackingSpec)
    publishing: PublishingSpec = Field(default_factory=PublishingSpec)
    container: ContainerSpec

    @classmethod
    def from_yaml(cls, path: Path | str) -> SftRunSpec:
        with Path(path).open("r", encoding="utf-8") as file:
            return cls.from_yaml_text(file.read(), source=str(path))

    @classmethod
    def from_yaml_text(cls, text: str, *, source: str = "<string>") -> SftRunSpec:
        payload = yaml.safe_load(text) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"SFT recipe must contain a YAML mapping: {source}")
        return cls.model_validate(payload)

    def recipe_digest(self) -> str:
        import hashlib
        import orjson

        payload = orjson.dumps(self.model_dump(mode="json"), option=orjson.OPT_SORT_KEYS)
        return hashlib.sha256(payload).hexdigest()
