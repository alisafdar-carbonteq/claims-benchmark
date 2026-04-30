# ClaimBench Architecture

ClaimBench uses a Carbonteq-aligned layered monorepo layout. `claimbench-core` defines shared schemas and artifact contracts. Functional packages own their workflows and depend on core contracts, not on each other’s implementation details.

## Package Layout

Each Python package follows the same shape:

```text
domain/                     # entities, value objects, domain errors
application/
  dto/                      # command/result/spec DTOs
  ports/                    # ABC ports, named *_port.py
  workflows/                # orchestration, named *_workflow.py
  services/                 # reusable application services and registries
infrastructure/
  services/                 # all concrete adapters, no nested adapter folders
presentation/
  cli/                      # Typer CLI entrypoints
  http/                     # FastAPI/HTTP entrypoints when needed
```

There are no `use_cases`, root `adapters`, root `contracts`, root `providers`, or root `cli` modules in functional packages. New developers should start from `application/workflows`, then inspect the ports used by the workflow, then add concrete implementations under `infrastructure/services`.

## Package Boundaries

```mermaid
flowchart LR
  Raw["Raw PDFs + CSVs"]
  Data["claimbench-data<br/>Readers, canonicalization, rendering, splits, publishing"]
  SFT["claimbench-sft<br/>Recipe, formatter, platform, tracker, publisher, image context"]
  Bench["claimbench-benchmark<br/>Inference provider, client, latency collector, parser, scorer"]
  Report["claimbench-report<br/>Quality + latency reports"]
  Review["claimbench-review<br/>Prediction review API"]
  EvalManifest["EvaluationDatasetManifest"]
  SftManifest["SftDatasetManifest"]
  ModelArtifacts["Model artifacts"]
  EvalRun["EvaluationRunManifest"]

  Raw --> Data
  Data --> EvalManifest
  Data --> SftManifest
  SftManifest --> SFT
  SFT --> ModelArtifacts
  EvalManifest --> Bench
  ModelArtifacts --> Bench
  Bench --> EvalRun
  EvalRun --> Report
  EvalRun --> Review
```

## Import Rules

- `claimbench-sft` may import `claimbench-core`, but not data, benchmark, report, or review.
- `claimbench-benchmark` may import `claimbench-core`, but not data builders, SFT, report, or review.
- `claimbench-report` reads run artifacts and may use core contracts; it owns all charts.
- `claimbench-review` may use core contracts and scoring services, but not data builders or SFT.
- Provider SDKs stay inside `infrastructure/services`.

## Design Decisions

- Dataset exchange happens through manifests and artifacts, not internal builders.
- Benchmark computes predictions, quality metrics, and provider-specific latency only.
- Cost logic is removed.
- Benchmark does not generate plots.
- SFT portability boundary is a Docker image built from package wheels, not a repository checkout.
- Prompt YAMLs live in `claimbench-core/resources/prompts` so all packages can use one versioned prompt catalog.
- Infrastructure adapters are intentionally grouped in one `infrastructure/services` directory per package for easier onboarding.
