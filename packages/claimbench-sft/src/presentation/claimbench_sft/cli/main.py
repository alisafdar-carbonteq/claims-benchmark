from __future__ import annotations

from pathlib import Path

import orjson
import typer

from claimbench_sft.infra.services.sft_adapter_registry_factory import default_sft_application


app = typer.Typer(help="ClaimBench SFT recipe validation, image context generation, and training.")


def _load_spec(path: Path | str):
    return default_sft_application().load_spec(path)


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
    typer.echo(str(default_sft_application().compile_spec(spec, overrides, output)))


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
    spec = default_sft_application().load_spec(spec_uri)
    manifest_path = default_sft_application().train(spec)
    typer.echo(str(manifest_path))


@app.command()
def inspect_manifest(path: Path) -> None:
    typer.echo(path.read_text(encoding="utf-8"))


def main() -> None:
    app()


if __name__ == "__main__":
    main()
