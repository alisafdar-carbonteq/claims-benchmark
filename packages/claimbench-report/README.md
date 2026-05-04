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

- `application/workflow/`: report, plot, analysis notebook, and data-explorer orchestration.
- `application/ports/`: ABC contracts for catalogs, selectors, loaders, renderers, and writers.
- `infra/services/`: local run catalog, selectors, matplotlib/marimo renderers, and bundle writer.
- sibling `src/presentation/claimbench_report/cli/`: CLI commands only.

Onboarding:

- Add new charts or report renderers in `infra/services`.
- Add new report orchestration in `application/workflow`.
- Keep all visualization code here; benchmark must not generate plots.
