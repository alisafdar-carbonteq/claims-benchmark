# Artifact Contracts

## Dataset Manifests

All datasets share `DatasetManifestBase`:

- `dataset_id`
- `dataset_version`
- `created_at`
- `source_raw_dataset`
- `row_count`
- `media_count`
- `schema_version`
- `prompt_catalog_version`
- `content_digest`
- `artifacts`

`EvaluationDatasetManifest` is for benchmark scoring. It points to benchmark samples, rendered media, and the ground-truth claim schema.

`SftDatasetManifest` is for supervised fine-tuning. It points to generic SFT rows, rendered media, and train/validation split metadata.

## Run Manifests

`EvaluationRunManifest` records a benchmark run:

- run name and timestamps
- evaluation dataset manifest
- model target and provider
- predictions, quality metrics, and latency artifacts

`SftRunManifest` records a training run:

- recipe digest
- SFT dataset manifest
- base model, platform, and fine-tune method
- container image
- tracker information
- adapter or merged-model artifacts

## Prediction Artifacts

Benchmark runs write:

- `predictions.jsonl`
- `sample_metrics.jsonl`
- `category_metrics.csv`
- `null_field_metrics.csv`
- `global_metrics.json`
- `latency_metrics.json`
- `evaluation_run_manifest.json`

No cost artifact is required or produced.

## Model Artifacts

SFT model artifacts are external references such as:

- Hugging Face LoRA adapter repositories
- Hugging Face merged model repositories
- tokenizer or processor files
- optional checkpoints
