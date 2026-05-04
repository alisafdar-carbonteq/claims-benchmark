# claimbench-data

Raw data processing package for ClaimBench.

Responsibilities:

- read raw CSV/PDF datasets
- canonicalize claim ground truth
- render PDFs to images
- build `EvaluationDatasetManifest`
- build generic `SftDatasetManifest`
- publish datasets to Hugging Face

CLI:

```bash
claimbench-data build-eval --raw-root data/raw/sample-c --output data/eval/sample-c
claimbench-data build-sft --raw-root data/raw/FCH-Dataset/Total-Predicted-Claims/CMS-1500 --output data/sft/fch-generic
claimbench-data publish --manifest data/sft/fch-generic/sft_dataset_manifest.json --to hf://org/dataset
```

This package must not import model providers, SFT trainer platforms, report code, or review UI/API code.

Layout:

- `application/workflow/`: dataset build and publish orchestration.
- `application/ports/`: ABC contracts for readers, renderers, writers, splitters, and publishers.
- `infra/services/`: concrete CSV, PDF, local JSONL, split, and Hugging Face adapters.
- sibling `src/presentation/claimbench_data/cli/`: CLI commands only.

Onboarding:

- Add a new raw dataset reader by defining/using a port in `application/ports` and placing the concrete implementation in `infra/services`.
- Add a new dataset workflow in `application/workflow`.
- Add new CLI flags in `src/presentation/claimbench_data/cli/main.py`, keeping business logic in workflows.
