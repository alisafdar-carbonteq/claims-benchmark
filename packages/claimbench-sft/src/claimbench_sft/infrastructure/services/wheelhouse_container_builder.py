from __future__ import annotations

from pathlib import Path
import subprocess

from claimbench_sft.application.ports.sft_port import ContainerBuilder
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


BASE_IMAGES = {
    "cuda126-py311-unsloth": "ghcr.io/astral-sh/uv:python3.11-bookworm-slim",
    "cuda126-py311-ms-swift": "ghcr.io/astral-sh/uv:python3.11-bookworm-slim",
}


class DockerfileRenderer:
    def render(self, spec: SftRunSpec, *, extras: list[str] | None = None) -> str:
        base_image = BASE_IMAGES.get(spec.container.profile, BASE_IMAGES["cuda126-py311-unsloth"])
        extra_suffix = ""
        if extras:
            extra_suffix = "[" + ",".join(sorted(set(extras))) + "]"
        return "\n".join(
            [
                f"FROM {base_image}",
                "ENV UV_SYSTEM_PYTHON=1",
                "WORKDIR /app",
                "COPY wheelhouse/ /tmp/wheelhouse/",
                "RUN set -eux; \\",
                "    core_wheel=\"$(find /tmp/wheelhouse -name 'claimbench_core-*.whl' | head -n 1)\"; \\",
                "    sft_wheel=\"$(find /tmp/wheelhouse -name 'claimbench_sft-*.whl' | head -n 1)\"; \\",
                "    uv pip install --system \"$core_wheel\"; \\",
                f"    uv pip install --system \"$sft_wheel{extra_suffix}\"",
                'ENV CLAIMBENCH_SFT_SPEC_URI=""',
                'CMD ["sh", "-lc", "claimbench-sft train --spec-uri \\"$CLAIMBENCH_SFT_SPEC_URI\\""]',
                "",
            ]
        )


class BuildContextPlanner(ContainerBuilder):
    name = "wheelhouse"

    def render(self, spec: SftRunSpec) -> str:
        return DockerfileRenderer().render(spec)

    def create_context(
        self,
        spec: SftRunSpec,
        output_dir: Path | str,
        *,
        build_wheels: bool = False,
        extras: list[str] | None = None,
    ) -> Path:
        output = Path(output_dir)
        output.mkdir(parents=True, exist_ok=True)
        wheelhouse = output / "wheelhouse"
        wheelhouse.mkdir(exist_ok=True)
        (output / "Dockerfile").write_text(DockerfileRenderer().render(spec, extras=extras), encoding="utf-8")
        (output / "README.md").write_text(
            "This context installs claimbench-core and claimbench-sft from wheelhouse only. "
            "GPU providers should pull the built image and run the claimbench-sft entrypoint.\n",
            encoding="utf-8",
        )
        if build_wheels:
            self._build_wheels(wheelhouse)
        return output

    def _build_wheels(self, wheelhouse: Path) -> None:
        for package in ("claimbench-core", "claimbench-sft"):
            subprocess.run(
                [
                    "uv",
                    "build",
                    "--package",
                    package,
                    "--out-dir",
                    str(wheelhouse),
                ],
                check=True,
            )
