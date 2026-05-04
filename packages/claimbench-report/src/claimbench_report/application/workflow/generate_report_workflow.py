from __future__ import annotations

from pathlib import Path

from claimbench_report.application.ports.report_port import ChartRenderer, ReportBundleWriter


class ReportApplication:
    def __init__(
        self,
        *,
        chart_renderer: ChartRenderer,
        bundle_writer: ReportBundleWriter,
    ) -> None:
        self.chart_renderer = chart_renderer
        self.bundle_writer = bundle_writer

    def generate(
        self,
        *,
        runs_dir: Path | str,
        output_dir: Path | str,
        overwrite: bool = False,
    ) -> list[Path]:
        paths = self.chart_renderer.render(
            runs_dir=runs_dir,
            output_dir=output_dir,
            overwrite=overwrite,
        )
        return self.bundle_writer.write(paths)
