from __future__ import annotations

from pathlib import Path
from typing import Any

from claimbench_report.application.ports.report_port import ChartRenderer, ReportBundleWriter, ReportDataLoader, RunCatalog, RunSelector
from claimbench_report.infrastructure.services.comparison_plot_service import (
    discover_complete_runs,
    generate_comparison_plots,
    select_latest_runs_by_variant,
)
from claimbench_report.application.workflows.generate_report_workflow import ReportApplication


class LocalRunCatalog(RunCatalog):
    def list_runs(self, runs_dir: Path | str) -> list[Any]:
        return discover_complete_runs(Path(runs_dir))


class LatestVariantRunSelector(RunSelector):
    def select(self, runs: list[Any]) -> list[Any]:
        return select_latest_runs_by_variant(runs)


class LocalReportDataLoader(ReportDataLoader):
    def __init__(
        self,
        *,
        run_catalog: RunCatalog | None = None,
        run_selector: RunSelector | None = None,
    ) -> None:
        self.run_catalog = run_catalog or LocalRunCatalog()
        self.run_selector = run_selector or LatestVariantRunSelector()

    def load(self, runs_dir: Path | str) -> list[Any]:
        return self.run_selector.select(self.run_catalog.list_runs(runs_dir))


class ComparisonChartRenderer(ChartRenderer):
    def render(self, *, runs_dir: Path | str, output_dir: Path | str, overwrite: bool = False) -> list[Path]:
        return generate_comparison_plots(runs_dir=runs_dir, output_dir=output_dir, overwrite=overwrite)


class LocalReportBundleWriter(ReportBundleWriter):
    def write(self, paths: list[Path]) -> list[Path]:
        return paths


def default_report_application() -> ReportApplication:
    return ReportApplication(
        chart_renderer=ComparisonChartRenderer(),
        bundle_writer=LocalReportBundleWriter(),
    )
