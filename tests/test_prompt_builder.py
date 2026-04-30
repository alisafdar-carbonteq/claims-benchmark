from __future__ import annotations

from pathlib import Path
from importlib import resources

from claimbench_core.infrastructure.services.yaml_prompt_repository import PromptBuilder
from claimbench_core.infrastructure.services.categories import SLUG_TO_PROMPT_FILE


def test_all_category_prompts_build() -> None:
    builder = PromptBuilder()

    for category in SLUG_TO_PROMPT_FILE:
        prompt = builder.build_prompt(category)

        assert "Please output the extracted information in exactly this JSON object shape:" in prompt
        assert '"patients": [' in prompt
        assert '"services": [' in prompt
        assert '"$defs"' not in prompt
        assert '"properties"' not in prompt
        assert '"required"' not in prompt
        assert category in prompt


def test_category_prompts_do_not_use_ambiguous_missing_value_wording() -> None:
    banned_phrases = (
        "make a guess",
        "wrong guess",
        "leave empty",
        "not present",
    )

    prompts_root = Path(str(resources.files("claimbench_core.resources.prompts")))
    for path in prompts_root.glob("*.yaml"):
        text = path.read_text(encoding="utf-8").lower()
        for phrase in banned_phrases:
            assert phrase not in text, f"{path} contains ambiguous phrase: {phrase}"
