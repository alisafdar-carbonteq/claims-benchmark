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

- `application/services/`: review query/application service.
- `application/ports/`: ABC contracts for run catalogs, dataset sources, PDF assets, scoring, and review record storage.
- `application/workflows/`: review API orchestration entrypoint.
- `infrastructure/services/`: local JSONL, PDF, prompt, scoring, and review-record adapters.
- `presentation/http/`: FastAPI app.
- `presentation/cli/`: CLI commands only.

Onboarding:

- Add new API routes in `presentation/http`, delegating to application services.
- Add new persistence or asset backends under `infrastructure/services`.
- Keep the React app independent; it should consume the HTTP API only.
