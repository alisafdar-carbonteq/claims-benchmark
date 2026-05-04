# claimbench-benchmark

Benchmark execution and scoring package for ClaimBench.

Responsibilities:

- load evaluation datasets
- call inference targets through provider adapters
- parse model responses
- score predictions against ground truth
- record provider-specific latency
- write `EvaluationRunManifest`

CLI:

```bash
claimbench-benchmark run --spec configs/benchmarks/example.yaml
claimbench-benchmark recompute-quality data/benchmark-runs/run-id --dataset-path data/eval/sample-c/dataset.jsonl
```

This package does not compute cost and does not generate plots.

Layout:

- `application/workflow/`: benchmark and quality recomputation orchestration.
- `application/ports/`: ABC contracts for datasets, providers, model clients, latency collectors, parsers, scorers, and run stores.
- `application/services/`: provider factory and reusable workflow services.
- `infra/services/`: concrete vLLM, Google GenAI, JSONL, latency, parser, and scorer adapters.
- sibling `src/presentation/claimbench_benchmark/cli/`: CLI commands only.

Onboarding:

- Add a new inference provider in `infra/services` and register it through the provider factory.
- Add a new parser/scorer/latency collector as an ABC implementation under `infra/services`.
- Keep benchmark workflows free of report plotting and cost logic.
