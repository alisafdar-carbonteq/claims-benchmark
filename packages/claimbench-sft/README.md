# claimbench-sft

Container-first SFT package for ClaimBench.

Responsibilities:

- validate typed YAML recipes into `SftRunSpec`
- format generic SFT rows into model-specific conversation dictionaries
- map recipes to trainer platforms such as Unsloth/TRL or ms-swift
- render Dockerfiles that install package wheels only
- train inside a prebuilt GPU image
- publish adapters or merged weights
- write `SftRunManifest`

CLI:

```bash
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
claimbench-sft train --spec-uri "$CLAIMBENCH_SFT_SPEC_URI"
```

This package must not manage GPU provider lifecycle and must not clone the repository on GPU providers.

Layout:

- `application/dto/`: typed recipe/spec and training result DTOs.
- `application/ports/`: ABC contracts for formatters, materializers, platforms, strategies, trackers, publishers, containers, and manifest writing.
- `application/workflows/`: recipe validation, dry-run, training, and build-context orchestration.
- `application/services/`: SFT adapter registry.
- `infrastructure/services/`: concrete model formatters, trainer platforms, fine-tune strategies, trackers, publishers, materializers, and container builders.
- `presentation/cli/`: CLI commands only.

Onboarding:

- Add a new model formatter in `infrastructure/services` and register it in the SFT adapter registry.
- Add a new trainer platform by implementing `TrainingPlatform` under `infrastructure/services`.
- Add a new tracker or publisher as an ABC implementation under `infrastructure/services`.
- Keep GPU-provider lifecycle outside this package; the portability boundary is the container image.
