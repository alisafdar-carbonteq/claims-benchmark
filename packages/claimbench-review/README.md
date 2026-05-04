# claimbench-review

Prediction review API package for ClaimBench.

Responsibilities:

- expose FastAPI endpoints for suites, runs, categories, documents, PDFs, and review records
- load benchmark and dataset artifacts
- persist immutable review records outside benchmark run directories

CLI:

```bash
claimbench-review serve --host 127.0.0.1 --port 8000
```

The React UI lives in `apps/prediction-review` and consumes this API only.

Layout:

- `application/ports/`: ABC contracts for run catalogs, dataset sources, PDF assets, scoring, and review record storage.
- `application/workflow/`: review API orchestration workflows.
- `infra/services/`: local JSONL, PDF, prompt, scoring, and review-record adapters.
- sibling `src/presentation/claimbench_review/http/`: FastAPI app.
- sibling `src/presentation/claimbench_review/cli/`: CLI commands only.

Onboarding:

- Add new API routes in `src/presentation/claimbench_review/http`, delegating to application workflows.
- Add new persistence or asset backends under `infra/services`.
- Keep the React app independent; it should consume the HTTP API only.
