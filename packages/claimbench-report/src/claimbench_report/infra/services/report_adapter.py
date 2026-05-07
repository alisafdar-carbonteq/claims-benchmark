from __future__ import annotations

from pathlib import Path
from typing import Any

from claimbench_report.application.ports.report_port import ChartRenderer, ReportBundleWriter, ReportDataLoader, RunCatalog, RunSelector
from claimbench_report.infra.services.comparison_chart_renderer_adapter import (
    discover_complete_runs,
    generate_comparison_plots,
    select_latest_runs_by_variant,
)
from claimbench_report.application.workflow.generate_report_workflow import ReportApplication


class LocalRunCatalog(RunCatalog):
    def list_runs(self, runs_dir: Path | str) -> list[Any]:
        return discover_complete_runs(Path(runs_dir))


class LatestVariantRunSelector(RunSelector):
    def select(self, runs: list[Any]) -> list[Any]:
        return select_latest_runs_by_variant(runs)


class LocalReportDataLoader(ReportDataLoader):
    def load(self, runs: list[Any]) -> list[Any]:
        return runs


class ComparisonChartRenderer(ChartRenderer):
    def render(self, *, report_data: Any, output_dir: Path | str, overwrite: bool = False) -> list[Path]:
        return generate_comparison_plots(runs=report_data, output_dir=output_dir, overwrite=overwrite)


class LocalReportBundleWriter(ReportBundleWriter):
    def write(self, paths: list[Path]) -> list[Path]:
        return paths


def default_report_application() -> ReportApplication:
    return ReportApplication(
        run_catalog=LocalRunCatalog(),
        run_selector=LatestVariantRunSelector(),
        data_loader=LocalReportDataLoader(),
        chart_renderer=ComparisonChartRenderer(),
        bundle_writer=LocalReportBundleWriter(),
    )
