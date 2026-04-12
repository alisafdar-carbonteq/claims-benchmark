from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

from claimbench.config.categories import SLUG_TO_PROMPT_FILE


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
    def __init__(self, prompts_dir: Path | str = "prompts") -> None:
        self.prompts_dir = Path(prompts_dir)

    def build_prompt(self, category: str) -> str:
        shared = self._load_yaml(self.prompts_dir / "shared_prompt.yaml")
        template = shared.get("template")
        if not isinstance(template, str) or not template.strip():
            raise ValueError("prompts/shared_prompt.yaml must contain a non-empty `template`")

        category_file = SLUG_TO_PROMPT_FILE.get(category)
        if category_file is None:
            known = ", ".join(sorted(SLUG_TO_PROMPT_FILE))
            raise ValueError(f"Unknown category {category!r}. Known categories: {known}")

        category_data = self._load_yaml(self.prompts_dir / category_file)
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
            "Output rules:\n"
            "- Return only one extracted claim JSON object.\n"
            "- Do not return the JSON Schema.\n"
            "- Do not wrap the output in markdown fences.\n"
            "- Do not include ```json.\n"
            "- Replace every placeholder value with an extracted value or null.\n"
            "- Use null for missing scalar fields that are nullable in the output shape.\n"
            "- Use empty arrays for missing list fields.\n"
            "- If there are no patients, return an empty patients array.\n"
            "- If a patient has no visible services, return an empty services array.\n"
        )

    @staticmethod
    def _load_yaml(path: Path) -> dict[str, Any]:
        if not path.exists():
            raise FileNotFoundError(f"Prompt file does not exist: {path}")
        with path.open("r", encoding="utf-8") as file:
            value = yaml.safe_load(file) or {}
        if not isinstance(value, dict):
            raise ValueError(f"Prompt file must contain a YAML mapping: {path}")
        return value
