from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import orjson

from claimbench_core.domain.artifacts import ArtifactRef, SftRunManifest
from claimbench_sft.application.ports.sft_port import SftRunManifestWriter as SftRunManifestWriterContract
from claimbench_sft.application.dto.sft_run_spec import SftRunSpec


class SftRunManifestWriter(SftRunManifestWriterContract):
    name = "default"

    def write(self, spec: SftRunSpec, model_artifacts: list[str]) -> Path:
        output_dir = Path(spec.run.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        manifest = SftRunManifest(
            run_id=spec.run.name,
            run_name=spec.run.name,
            created_at=datetime.now(timezone.utc),
            completed_at=datetime.now(timezone.utc),
            dataset_manifest=spec.dataset.manifest,
            recipe_digest=spec.recipe_digest(),
            model_id=spec.model.id,
            platform=spec.platform.name,
            fine_tune_method=spec.fine_tune.method,
            container_image=spec.container.image,
            tracking_uri=spec.tracking.project,
            model_artifacts=[
                ArtifactRef(uri=artifact, media_type="application/vnd.huggingface.model")
                for artifact in model_artifacts
            ],
            output_dir=output_dir.as_posix(),
        )
        path = output_dir / "sft_run_manifest.json"
        path.write_bytes(orjson.dumps(manifest.model_dump(mode="json"), option=orjson.OPT_INDENT_2))
        return path
