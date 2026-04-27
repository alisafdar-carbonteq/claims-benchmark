from __future__ import annotations

from pathlib import Path
from typing import Any

import orjson
import typer
from rich.console import Console


app = typer.Typer(help="Materialize a Hugging Face SFT dataset as local JSONL and images.")
console = Console()


@app.command()
def main(
    dataset_id: str = typer.Option(..., help="Hugging Face dataset repo ID."),
    output_dir: Path = typer.Option(..., help="Directory that will receive train/validation JSONL."),
    image_dir: Path | None = typer.Option(None, help="Directory for decoded images."),
    splits: list[str] | None = typer.Option(None, help="Dataset splits to materialize."),
) -> None:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Install `datasets` to materialize Hugging Face datasets.") from exc

    dataset = load_dataset(dataset_id)
    selected_splits = splits or list(dataset.keys())
    image_root = image_dir or output_dir / "images"

    output_dir.mkdir(parents=True, exist_ok=True)
    image_root.mkdir(parents=True, exist_ok=True)

    for split in selected_splits:
        if split not in dataset:
            raise typer.BadParameter(f"Dataset {dataset_id} has no split {split!r}")

        rows = []
        for index, row in enumerate(dataset[split]):
            row = dict(row)
            row["images"] = [
                _materialize_image(image, image_root / split, row.get("sample_id"), index, image_index)
                for image_index, image in enumerate(row.get("images") or [])
            ]
            row["messages"] = _rewrite_message_image_paths(row.get("messages"), row["images"])
            rows.append(row)

        path = output_dir / f"{split}.jsonl"
        with path.open("wb") as file:
            for row in rows:
                file.write(orjson.dumps(row, option=orjson.OPT_APPEND_NEWLINE))
        console.print(f"Wrote {len(rows)} rows to {path}")


def _materialize_image(
    image: Any,
    split_image_dir: Path,
    sample_id: Any,
    row_index: int,
    image_index: int,
) -> str:
    split_image_dir.mkdir(parents=True, exist_ok=True)
    safe_sample_id = _safe_name(str(sample_id or f"row-{row_index:06d}"))
    output_path = split_image_dir / f"{safe_sample_id}_{image_index:03d}.png"

    if isinstance(image, str):
        source = Path(image)
        if source.exists():
            return source.resolve().as_posix()
        raise FileNotFoundError(f"Image path from dataset does not exist locally: {image}")

    if isinstance(image, dict) and image.get("path"):
        source = Path(str(image["path"]))
        if source.exists():
            return source.resolve().as_posix()
        if image.get("bytes"):
            output_path.write_bytes(image["bytes"])
            return output_path.resolve().as_posix()

    if hasattr(image, "save"):
        image.save(output_path)
        return output_path.resolve().as_posix()

    raise TypeError(f"Unsupported image value in dataset: {type(image)!r}")


def _rewrite_message_image_paths(messages: Any, image_paths: list[str]) -> Any:
    if not isinstance(messages, list):
        return messages

    next_image_index = 0
    rewritten_messages = []
    for message in messages:
        if not isinstance(message, dict):
            rewritten_messages.append(message)
            continue
        content = message.get("content")
        if not isinstance(content, list):
            rewritten_messages.append(message)
            continue

        rewritten_content = []
        for part in content:
            if (
                isinstance(part, dict)
                and part.get("type") == "image"
                and next_image_index < len(image_paths)
            ):
                rewritten_content.append({**part, "image": image_paths[next_image_index]})
                next_image_index += 1
            else:
                rewritten_content.append(part)
        rewritten_messages.append({**message, "content": rewritten_content})
    return rewritten_messages


def _safe_name(value: str) -> str:
    return "".join(char if char.isalnum() or char in {"-", "_"} else "-" for char in value)


if __name__ == "__main__":
    app()
