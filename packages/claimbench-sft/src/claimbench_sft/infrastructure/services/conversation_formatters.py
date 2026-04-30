from __future__ import annotations

from io import BytesIO
import re
from typing import Any

from claimbench_core.application.services.registry_service import Registry
from claimbench_sft.application.ports.sft_port import ConversationFormatter


class GemmaVisionMessagesFormatter(ConversationFormatter):
    name = "gemma_vision_messages"

    def format_row(self, row: dict[str, Any]) -> dict[str, Any]:
        if "messages" in row:
            return {"messages": row["messages"]}
        images = [_coerce_image(image) for image in _row_image_values(row)]
        return {
            "messages": [
                {
                    "role": "user",
                    "content": [
                        *[{"type": "image", "image": image} for image in images],
                        {"type": "text", "text": row["prompt"]},
                    ],
                },
                {"role": "assistant", "content": [{"type": "text", "text": row["target_json"]}]},
            ]
        }


class QianfanImagePlaceholderFormatter(ConversationFormatter):
    name = "qianfan_image_placeholders"

    def format_row(self, row: dict[str, Any]) -> dict[str, Any]:
        image_values = list(_row_image_values(row))
        placeholders = "\n".join("<image>" for _ in image_values)
        user_content = f"{placeholders}\n{row['prompt']}" if placeholders else row["prompt"]
        return {
            "messages": [
                {"role": "user", "content": user_content},
                {"role": "assistant", "content": row["target_json"]},
            ],
            "images": image_values,
        }


def default_formatter_registry() -> Registry[ConversationFormatter]:
    registry: Registry[ConversationFormatter] = Registry()
    registry.register(GemmaVisionMessagesFormatter.name, GemmaVisionMessagesFormatter())
    registry.register(QianfanImagePlaceholderFormatter.name, QianfanImagePlaceholderFormatter())
    return registry


def _row_image_values(row: dict[str, Any]) -> list[Any]:
    hub_images = [
        row[column]
        for column in sorted(row)
        if _is_hub_image_column(column) and row.get(column) is not None
    ]
    if hub_images:
        return hub_images
    return list(row.get("images") or row.get("image_paths") or [])


def _coerce_image(value: Any) -> Any:
    if isinstance(value, str):
        from PIL import Image

        return Image.open(value).convert("RGB")
    if isinstance(value, dict) and "path" in value and value["path"]:
        from PIL import Image

        return Image.open(value["path"]).convert("RGB")
    if isinstance(value, dict) and value.get("bytes"):
        from PIL import Image

        return Image.open(BytesIO(value["bytes"])).convert("RGB")
    return value


def _is_hub_image_column(value: str) -> bool:
    return re.fullmatch(r"image_\d{3}", value) is not None
