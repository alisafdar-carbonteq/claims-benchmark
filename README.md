# ClaimBench

ClaimBench is a `uv` workspace for medical claim extraction datasets, benchmarks, SFT training, reports, and prediction review.

## Packages

| Package | Responsibility |
| --- | --- |
| `claimbench-core` | Shared schemas, prompt catalog, manifests, ports, and utilities. |
| `claimbench-data` | Raw PDF/CSV processing into evaluation and generic SFT datasets. |
| `claimbench-benchmark` | Benchmark execution, response parsing, scoring, and provider-specific latency. |
| `claimbench-sft` | Typed SFT recipes, model formatters, trainer adapters, tracking, publishing, and Dockerfile rendering. |
| `claimbench-report` | Quality and latency reports from completed benchmark artifacts. |
| `claimbench-review` | FastAPI prediction review API and review record persistence. |

The React review UI remains in `apps/prediction-review` and consumes only the `claimbench-review` API.

## Setup

```bash
uv sync --all-packages --group dev
uv run pytest
```

## End-To-End Workflow

```bash
claimbench-data build-eval \
  --raw-root data/raw/sample-c \
  --output data/eval/sample-c

claimbench-data build-sft \
  --raw-root data/raw/FCH-Dataset/Total-Predicted-Claims/CMS-1500 \
  --output data/sft/fch-generic \
  --validation-ratio 0.2 \
  --seed 3407

claimbench-data publish \
  --manifest data/sft/fch-generic/sft_dataset_manifest.json \
  --to hf://carbonteq/fch-cms1500-generic-sft

claimbench-sft validate packages/claimbench-sft/recipes/gemma4_e4b.yaml
claimbench-sft dry-run packages/claimbench-sft/recipes/gemma4_e4b.yaml
claimbench-sft compile-spec packages/claimbench-sft/recipes/gemma4_e4b.yaml \
  --set dataset.manifest=data/sft/fch-generic/sft_dataset_manifest.json \
  --output dist/gemma4_e4b.local.yaml
claimbench-sft build-context dist/gemma4_e4b.local.yaml dist/sft-image-context \
  --build-wheels \
  --extra unsloth \
  --extra trl \
  --extra tracking

claimbench-benchmark run --spec configs/benchmarks/gemma4-e4b-fch-cms1500.yaml
claimbench-report generate --runs data/benchmark-runs --output reports/gemma4-e4b-fch-cms1500
claimbench-review serve --host 127.0.0.1 --port 8000
```

## Boundaries

Packages exchange information through JSONL files, manifests, and public package APIs. Workflow packages do not import each other’s private adapters. SFT runs through prebuilt container images; GPU providers never clone this repository.

## Package Layout

Each Python package uses the same onboarding-friendly layout:

```text
domain/
application/
  dto/
  ports/
  workflow/
  services/
infra/
  services/
../presentation/<package>/
  cli/
```

Add new orchestration in `application/workflow`, new ABC contracts in `application/ports`, concrete adapters in `infra/services`, and transport entrypoints in sibling `src/presentation/<package>`.

See:
- `docs/architecture.md`
- `docs/artifact-contracts.md`
- `docs/sft-container-runtime.md`
