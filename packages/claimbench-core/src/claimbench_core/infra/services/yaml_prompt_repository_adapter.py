from __future__ import annotations

import json
from importlib import resources
from pathlib import Path
from typing import Any

import yaml

from claimbench_core.application.ports.core_port import PromptRepository
from claimbench_core.domain.categories import SLUG_TO_PROMPT_FILE


CLAIM_OUTPUT_TEMPLATE = {
    "vendor": None,
    "facility": None,
    "invoiceNumber": None,
    "taxId": None,
    "patients": [
        {
            "firstName": None,
            "lastName": None,
            "middleName": None,
            "hospitalAdmitDate": None,
            "hospitalReleaseDate": None,
            "dob": None,
            "physician": None,
            "gender": None,
            "services": [
                {
                    "dos": None,
                    "cptCode": None,
                    "modifiers": [],
                    "charge": 0,
                }
            ],
        }
    ],
}


class PromptBuilder:
    def __init__(self, prompts_dir: Path | str | None = None) -> None:
        self.prompts_dir = Path(prompts_dir) if prompts_dir is not None else None

    def build_prompt(self, category: str) -> str:
        shared = self._load_yaml("shared_prompt.yaml")
        template = shared.get("template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError("prompts/shared_prompt.yaml must contain a non-empty `template`")

        category_file = SLUG_TO_PROMPT_FILE.get(category)
        if category_file is None:
            known = ", ".join(sorted(SLUG_TO_PROMPT_FILE))
            raise ValueError(f"Unknown category {category!r}. Known categories: {known}")

        category_data = self._load_yaml(category_file)
        document_class = category_data.get("document_class")
        context = category_data.get("context")
        if not isinstance(document_class, str) or not document_class.strip():
            raise ValueError(f"{category_file} must contain a non-empty `document_class`")
        if not isinstance(context, str) or not context.strip():
            raise ValueError(f"{category_file} must contain a non-empty `context`")

        prompt = template.format(document_class=document_class, context=context)
        template_json = json.dumps(CLAIM_OUTPUT_TEMPLATE, indent=2, ensure_ascii=False)
        return (
            f"{prompt.rstrip()}\n\n"
            "Please output the extracted information in exactly this JSON object shape:\n"
            f"{template_json}\n\n"
        )

    def _load_yaml(self, filename: str) -> dict[str, Any]:
        if self.prompts_dir is not None:
            path = self.prompts_dir / filename
            if not path.exists():
                raise FileNotFoundError(f"Prompt file does not exist: {path}")
            with path.open("r", encoding="utf-8") as file:
                value = yaml.safe_load(file) or {}
        else:
            prompt_ref = resources.files("claimbench_core.resources.prompts").joinpath(filename)
            if not prompt_ref.is_file():
                raise FileNotFoundError(f"Prompt file does not exist: {filename}")
            value = yaml.safe_load(prompt_ref.read_text(encoding="utf-8")) or {}
        if not isinstance(value, dict):
            raise ValueError(f"Prompt file must contain a YAML mapping: {filename}")
        return value


class YamlPromptRepository(PromptRepository):
    def __init__(self, prompts_dir: Path | str | None = None) -> None:
        self.prompt_builder = PromptBuilder(prompts_dir)

    def load_prompt(self, prompt_id: str) -> str:
        return self.prompt_builder.build_prompt(prompt_id)
