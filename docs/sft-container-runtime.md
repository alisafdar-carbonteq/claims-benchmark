# SFT Container Runtime

`claimbench-sft` is provider-neutral. It does not create Runpod pods, manage cloud lifecycle, or clone the repository on GPU machines.

## Runtime Contract

The GPU provider receives a prebuilt image and runs:

```bash
claimbench-sft train --spec-uri "$CLAIMBENCH_SFT_SPEC_URI"
```

Required runtime inputs:

- `CLAIMBENCH_SFT_SPEC_URI`
- `HF_TOKEN` when datasets or model publishing use Hugging Face
- `WANDB_API_KEY` when W&B tracking is enabled
- writable `/workspace`
- CUDA-visible GPU

## Image Build Strategy

The image build context contains only:

- `Dockerfile`
- `wheelhouse/`
- optional constraints or entrypoint assets

The generated Dockerfile installs package wheels:

```dockerfile
COPY wheelhouse/ /tmp/wheelhouse/
RUN set -eux; \
    core_wheel="$(find /tmp/wheelhouse -name 'claimbench_core-*.whl' | head -n 1)"; \
    sft_wheel="$(find /tmp/wheelhouse -name 'claimbench_sft-*.whl' | head -n 1)"; \
    uv pip install --system "$core_wheel"; \
    uv pip install --system "$sft_wheel[tracking,trl,unsloth]"
```

It must not use `COPY . /app`, `git clone`, or sparse checkout.

## Runpod Template Example

```text
Image: ghcr.io/<org>/claimbench-sft-gemma4-e4b:<git-sha>
Start command: claimbench-sft train --spec-uri "$CLAIMBENCH_SFT_SPEC_URI"
Env: CLAIMBENCH_SFT_SPEC_URI, HF_TOKEN, WANDB_API_KEY
Volume: /workspace
```

Runpod is only a runtime for the container. The reusable abstraction is the image contract.
