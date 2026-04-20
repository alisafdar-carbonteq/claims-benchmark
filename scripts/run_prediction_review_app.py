from __future__ import annotations

from pathlib import Path

import typer
import uvicorn

from claimbench.review_app.app import create_app


app = typer.Typer(help="Run the local ClaimBench prediction review app.")


@app.command()
def main(
    host: str = typer.Option("127.0.0.1", help="Host to bind."),
    port: int = typer.Option(8000, help="Port to bind."),
) -> None:
    review_app = create_app(Path.cwd())
    uvicorn.run(review_app, host=host, port=port)


if __name__ == "__main__":
    app()
