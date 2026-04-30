# ClaimBench Architecture

ClaimBench uses a Carbonteq-aligned layered monorepo layout. The system is split into independent packages that do not call each other directly; they exchange information through manifests, JSONL artifacts, run folders, model artifacts, and public CLIs. `claimbench-core` defines shared schemas and artifact contracts. Functional packages own their workflows and depend on core contracts, not on each other's implementation details.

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

The main rule is: workflows depend on abstractions, concrete adapters live in infrastructure, and packages communicate through artifacts rather than internal imports.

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

## claimbench-core

Shared contracts package. It owns common schemas, manifests, prompt contracts, artifact references, and shared ABC ports. It must stay lightweight and must not depend on provider SDKs or other ClaimBench packages.

Main abstractions:

- Dataset and run manifests.
- Prompt repository.
- Artifact, dataset, run, publisher, clock, and ID ports.
- Shared registry helper.

```mermaid
flowchart LR
  Schemas["Schemas"] --> Contracts["Core contracts"]
  Prompts["Prompt YAMLs"] --> Contracts
  Contracts --> Packages["Used by all packages"]
```

## claimbench-data

Builds clean datasets from raw PDFs and CSVs. It creates evaluation datasets for benchmarking and generic SFT datasets for training. It does not know about models, trainers, benchmarks, reports, or review UI.

Main abstractions:

- Raw dataset locator/reader.
- Ground truth extractor.
- Claim canonicalizer.
- PDF renderer.
- Split strategy.
- Dataset writer and publisher.

```mermaid
flowchart LR
  Raw["Raw PDFs + CSVs"] --> Locate["Locate/read raw data"]
  Locate --> Extract["Extract ground truth"]
  Extract --> Canonicalize["Canonicalize claims"]
  Canonicalize --> Render["Render PDFs"]
  Render --> Split["Split if SFT"]
  Split --> Write["Write JSONL + manifest"]
```

## claimbench-benchmark

Runs benchmark evaluation against any real inference target, such as vLLM, Google GenAI, or an already-served model. It computes predictions, quality metrics, and provider-specific latency only. It does not generate plots or cost artifacts.

Main abstractions:

- Benchmark run spec.
- Inference provider.
- Serving provider.
- Model client.
- Latency collector.
- Response parser.
- Scorer.
- Benchmark run store.

```mermaid
flowchart LR
  Spec["BenchmarkRunSpec"] --> Dataset["Load evaluation dataset"]
  Dataset --> Provider["Resolve provider/client"]
  Provider --> Predict["Run model predictions"]
  Predict --> Parse["Parse responses"]
  Parse --> Score["Score quality"]
  Score --> Store["Write run artifacts + manifest"]
```

## claimbench-sft

Runs reproducible SFT through typed recipes and container images. The GPU provider does not clone the repo. It only pulls a prebuilt image and runs `claimbench-sft train`.

Main abstractions:

- SFT run spec.
- Dataset materializer.
- Conversation formatter.
- Fine-tune strategy.
- Training platform.
- Experiment tracker.
- Model publisher.
- Container builder.
- SFT run manifest writer.

```mermaid
flowchart LR
  Recipe["SFT recipe"] --> Spec["SftRunSpec"]
  Spec --> Dataset["Load SFT manifest"]
  Dataset --> Format["Format conversations"]
  Format --> Platform["Training platform"]
  Platform --> Track["Track metrics"]
  Platform --> Publish["Publish weights"]
  Publish --> Manifest["SftRunManifest"]
```

## claimbench-report

Generates reports from completed benchmark runs. This is the only package that creates charts and report visuals. It reads run artifacts and produces report bundles.

Main abstractions:

- Run catalog.
- Run selector.
- Report data loader.
- Chart renderer.
- Report renderer.
- Report bundle writer.

```mermaid
flowchart LR
  Runs["Benchmark run folders"] --> Catalog["Load run catalog"]
  Catalog --> Select["Select runs"]
  Select --> Load["Load metrics"]
  Load --> Charts["Render charts"]
  Charts --> Report["Write report bundle"]
```

## claimbench-review

Serves the prediction review API. It loads datasets, runs, PDFs, prompts, predictions, and review records. The React app consumes this API only.

Main abstractions:

- Review run catalog.
- Dataset source.
- Prompt repository.
- Review record store.
- PDF asset store.
- Scoring service.

```mermaid
flowchart LR
  API["FastAPI routes"] --> Workflows["Review workflows"]
  Workflows --> Runs["Load runs"]
  Workflows --> Dataset["Load dataset"]
  Workflows --> PDF["Load PDFs"]
  Workflows --> Records["Read/write reviews"]
```

## Import Rules

- `claimbench-sft` may import `claimbench-core`, but not data, benchmark, report, or review.
- `claimbench-benchmark` may import `claimbench-core`, but not data builders, SFT, report, or review.
- `claimbench-report` reads run artifacts and may use core contracts; it owns all charts.
- `claimbench-review` may use core contracts and scoring services, but not data builders or SFT.
- Provider SDKs stay inside `infrastructure/services`.

## Design Decisions

- Cost logic is removed from the codebase.
- SFT portability boundary is a Docker image built from package wheels, not a repository checkout.
- Prompt YAMLs live in `claimbench-core/resources/prompts` so all packages can use one versioned prompt catalog.
