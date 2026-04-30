from __future__ import annotations

from pathlib import Path
from urllib.request import urlopen
from typing import Any

import orjson
import typer
import yaml

from claimbench_sft.application.dto.sft_run_spec import SftRunSpec
from claimbench_sft.infrastructure.services.sft_adapter_registry_factory import default_sft_application


app = typer.Typer(help="ClaimBench SFT recipe validation, image context generation, and training.")


def _load_spec(path: Path | str) -> SftRunSpec:
    return SftRunSpec.from_yaml(path)


def _load_spec_uri(uri: str) -> SftRunSpec:
    if uri.startswith("file://"):
        return SftRunSpec.from_yaml(uri.removeprefix("file://"))
    if uri.startswith("hf://"):
        from huggingface_hub import hf_hub_download

        parts = uri.removeprefix("hf://").split("/", maxsplit=2)
        if len(parts) != 3:
            raise typer.BadParameter("HF spec URI must look like hf://org/repo/path.yaml")
        local_path = hf_hub_download(
            repo_id=f"{parts[0]}/{parts[1]}",
            filename=parts[2],
            repo_type="dataset",
        )
        return SftRunSpec.from_yaml(local_path)
    if uri.startswith(("http://", "https://")):
        with urlopen(uri, timeout=30) as response:
            text = response.read().decode("utf-8")
        return SftRunSpec.from_yaml_text(text, source=uri)
    return SftRunSpec.from_yaml(uri)


def _coerce_override_value(value: str) -> Any:
    parsed = yaml.safe_load(value)
    return value if parsed is None and value.strip().lower() != "null" else parsed


def _apply_override(payload: dict[str, Any], dotted_path: str, value: Any) -> None:
    parts = dotted_path.split(".")
    if not parts or any(not part for part in parts):
        raise typer.BadParameter(f"Invalid override path: {dotted_path}")
    cursor: dict[str, Any] = payload
    for part in parts[:-1]:
        next_value = cursor.setdefault(part, {})
        if not isinstance(next_value, dict):
            raise typer.BadParameter(f"Cannot set nested value under non-mapping path: {dotted_path}")
        cursor = next_value
    cursor[parts[-1]] = value


@app.command()
def validate(recipe: Path) -> None:
    spec = _load_spec(recipe)
    default_sft_application().validate(spec)
    typer.echo(f"valid: {spec.run.name}")


@app.command()
def dry_run(recipe: Path) -> None:
    spec = _load_spec(recipe)
    payload = default_sft_application().dry_run(spec).to_dict()
    typer.echo(orjson.dumps(payload, option=orjson.OPT_INDENT_2).decode("utf-8"))


@app.command()
def compile_spec(
    recipe: Path,
    output: Path = typer.Option(..., help="Compiled recipe output path."),
    overrides: list[str] = typer.Option(
        [],
        "--set",
        help="Override a recipe value with dotted.path=value syntax.",
    ),
) -> None:
    spec = _load_spec(recipe)
    payload = spec.model_dump(mode="json")
    for item in overrides:
        if "=" not in item:
            raise typer.BadParameter(f"Override must use dotted.path=value syntax: {item}")
        key, value = item.split("=", maxsplit=1)
        _apply_override(payload, key, _coerce_override_value(value))
    compiled = SftRunSpec.model_validate(payload)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(yaml.safe_dump(compiled.model_dump(mode="json"), sort_keys=False), encoding="utf-8")
    typer.echo(str(output))


@app.command()
def render_dockerfile(recipe: Path, output: Path | None = None) -> None:
    spec = _load_spec(recipe)
    dockerfile = default_sft_application().render_dockerfile(spec)
    if output is None:
        typer.echo(dockerfile)
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(dockerfile, encoding="utf-8")
    typer.echo(str(output))


@app.command()
def build_context(
    recipe: Path,
    output: Path,
    build_wheels: bool = typer.Option(False, "--build-wheels"),
    extras: list[str] = typer.Option([], "--extra"),
) -> None:
    spec = _load_spec(recipe)
    context = default_sft_application().build_context(
        spec,
        output,
        build_wheels=build_wheels,
        extras=extras,
    )
    typer.echo(str(context))


@app.command()
def train(spec_uri: str = typer.Option(..., envvar="CLAIMBENCH_SFT_SPEC_URI")) -> None:
    spec = _load_spec_uri(spec_uri)
    manifest_path = default_sft_application().train(spec)
    typer.echo(str(manifest_path))


@app.command()
def inspect_manifest(path: Path) -> None:
    typer.echo(path.read_text(encoding="utf-8"))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
