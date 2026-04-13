from __future__ import annotations

from pathlib import Path

import orjson
import typer
from rich.console import Console

from claimbench.adapters.observability.vllm_metrics import summarize_server_latency
from claimbench.utils.jsonl import read_jsonl


app = typer.Typer(help="Summarize vLLM latency fields from sample_metrics.jsonl.")
console = Console()


@app.command()
def main(
    sample_metrics_path: Path = typer.Argument(..., help="Path to sample_metrics.jsonl."),
    output_path: Path = typer.Argument(..., help="Output latency_metrics.json path."),
) -> None:
    records = list(read_jsonl(sample_metrics_path))
    summary = summarize_server_latency(records)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_bytes(orjson.dumps(summary, option=orjson.OPT_INDENT_2))
    console.print(f"Wrote latency summary to {output_path}")


if __name__ == "__main__":
    app()
