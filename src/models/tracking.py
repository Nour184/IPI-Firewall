"""Experiment tracking wrapper (W&B with automatic local JSONL fallback)."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from .config import TrainConfig

try:
    import wandb as _wandb
except ImportError:  # pragma: no cover - optional Colab/training dependency
    _wandb = None


class ExperimentLogger:
    """Logs scalar metrics and summaries to W&B (optional) and local ``metrics.jsonl``."""

    def __init__(self, config: TrainConfig, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.metrics_path = self.output_dir / "metrics.jsonl"
        self._wandb_run: Any = None

        if config.use_wandb and _wandb is not None:
            self._wandb_run = _wandb.init(
                project=config.wandb_project,
                entity=config.wandb_entity,
                name=config.run_name,
                tags=list(config.wandb_tags),
                config=config.to_dict(),
            )

    @property
    def wandb_active(self) -> bool:
        return self._wandb_run is not None

    @property
    def wandb_meta(self) -> dict[str, Any] | None:
        """Return ``{id, project, entity}`` so ``src/test.py`` can resume this run."""
        if self._wandb_run is None:
            return None
        return {
            "id": getattr(self._wandb_run, "id", None),
            "project": getattr(self._wandb_run, "project", None),
            "entity": getattr(self._wandb_run, "entity", None),
        }

    def log(self, metrics: Mapping[str, Any], *, step: int | None = None) -> None:
        record = dict(metrics)
        if step is not None:
            record["step"] = step
        with self.metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        if self._wandb_run is not None:
            self._wandb_run.log(dict(metrics), step=step)

    def log_summary(self, summary: Mapping[str, Any]) -> None:
        summary_path = self.output_dir / "summary.json"
        summary_path.write_text(
            json.dumps(dict(summary), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if self._wandb_run is not None:
            for key, value in summary.items():
                self._wandb_run.summary[key] = value

    def log_artifact(
        self,
        local_dir: Path,
        *,
        name: str,
        artifact_type: str = "model",
        metadata: Mapping[str, Any] | None = None,
    ) -> bool:
        """Upload a checkpoint directory as a versioned W&B Artifact."""
        if self._wandb_run is None or _wandb is None:
            return False
        artifact = _wandb.Artifact(
            name=name,
            type=artifact_type,
            metadata=dict(metadata) if metadata else None,
        )
        artifact.add_dir(str(local_dir))
        self._wandb_run.log_artifact(artifact)
        return True

    def finish(self) -> None:
        if self._wandb_run is not None:
            self._wandb_run.finish()
            self._wandb_run = None


__all__ = ["ExperimentLogger"]
