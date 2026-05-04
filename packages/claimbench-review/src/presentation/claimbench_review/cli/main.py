from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from presentation.claimbench_review.http.app import create_app


app = typer.Typer(help="ClaimBench prediction review API.")


@app.callback()
def callback() -> None:
    """Serve the prediction review API."""


@app.command()
def serve(
    repo_root: Path = typer.Option(Path.cwd(), help="ClaimBench repository root."),
    host: str = typer.Option("127.0.0.1"),
    port: int = typer.Option(8000),
) -> None:
    uvicorn.run(create_app(repo_root), host=host, port=port)


def main() -> None:
    app()


if __name__ == "__main__":
    main()
