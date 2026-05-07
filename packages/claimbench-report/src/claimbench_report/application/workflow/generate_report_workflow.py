from __future__ import annotations

from pathlib import Path

from claimbench_report.application.ports.report_port import (
    ChartRenderer,
    ReportBundleWriter,
    ReportDataLoader,
    RunCatalog,
    RunSelector,
)


class ReportApplication:
    def __init__(
        self,
        *,
        run_catalog: RunCatalog,
        run_selector: RunSelector,
        data_loader: ReportDataLoader,
        chart_renderer: ChartRenderer,
        bundle_writer: ReportBundleWriter,
    ) -> None:
        self.run_catalog = run_catalog
        self.run_selector = run_selector
        self.data_loader = data_loader
        self.chart_renderer = chart_renderer
        self.bundle_writer = bundle_writer

    def generate(
        self,
        *,
        runs_dir: Path | str,
        output_dir: Path | str,
        overwrite: bool = False,
    ) -> list[Path]:
        runs = self.run_selector.select(self.run_catalog.list_runs(runs_dir))
        report_data = self.data_loader.load(runs)
        paths = self.chart_renderer.render(
            report_data=report_data,
            output_dir=output_dir,
            overwrite=overwrite,
        )
        return self.bundle_writer.write(paths)
