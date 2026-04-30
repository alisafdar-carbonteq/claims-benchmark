# claimbench-report

Report generation package for ClaimBench.

Responsibilities:

- load completed benchmark artifacts
- select runs for comparison
- render quality and latency tables/charts
- generate report bundles or notebooks

CLI:

```bash
claimbench-report generate --runs data/benchmark-runs --output reports/example
```

This package owns all plots. It does not compute benchmark predictions, call providers, train models, or generate cost graphs.

Layout:

- `application/workflows/`: report, plot, analysis notebook, and data-explorer orchestration.
- `application/ports/`: ABC contracts for catalogs, selectors, loaders, renderers, and writers.
- `infrastructure/services/`: local run catalog, selectors, matplotlib/marimo renderers, bundle writer, and report template.
- `presentation/cli/`: CLI commands only.

Onboarding:

- Add new charts or report renderers in `infrastructure/services`.
- Add new report orchestration in `application/workflows`.
- Keep all visualization code here; benchmark must not generate plots.
