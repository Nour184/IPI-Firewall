"""Unit tests for core Oracle base contracts, config loading, metrics, and logger."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import pytest

from models import (
    ExperimentLogger,
    Oracle,
    TrainConfig,
    compute_auroc,
    compute_binary_metrics,
    get_model_class,
    load_oracle,
    register_model,
    tune_threshold,
)


def test_train_config_loads_yaml_with_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "exp.yaml"
    cfg_file.write_text(
        "run_name: test_run\nmodel_type: transformer\nepochs: 5\nlearning_rate: 3.0e-5\n",
        encoding="utf-8",
    )
    cfg = TrainConfig.from_file(cfg_file, overrides={"epochs": 2, "seed": 99, "batch_size": None})
    assert cfg.run_name == "test_run"
    assert cfg.epochs == 2
    assert cfg.seed == 99
    assert cfg.learning_rate == pytest.approx(3e-5)
    assert cfg.batch_size == 16  # default preserved when override is None


def test_train_config_rejects_unknown_keys(tmp_path: Path) -> None:
    cfg_file = tmp_path / "bad.yaml"
    cfg_file.write_text("nonexistent_flag: 123\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown TrainConfig"):
        TrainConfig.from_file(cfg_file)


def test_binary_metrics_and_auroc_with_ties() -> None:
    labels = [0, 0, 1, 1]
    probs = [0.1, 0.4, 0.6, 0.9]
    metrics = compute_binary_metrics(labels, probs, threshold=0.5)
    assert metrics["f1"] == pytest.approx(1.0)
    assert metrics["precision"] == pytest.approx(1.0)
    assert metrics["recall"] == pytest.approx(1.0)
    assert metrics["fpr"] == pytest.approx(0.0)
    assert metrics["auroc"] == pytest.approx(1.0)

    # All-tied probabilities -> AUROC = 0.5
    assert compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]) == pytest.approx(0.5)


def test_tune_threshold_finds_optimal_cutoff() -> None:
    labels = [0, 0, 0, 1, 1, 1]
    probs = [0.05, 0.15, 0.25, 0.35, 0.40, 0.45]
    # At default 0.5, recall is 0; optimal cutoff lies in (0.25, 0.35]
    thresh, metrics = tune_threshold(labels, probs)
    assert 0.25 < thresh <= 0.35
    assert metrics["f1"] == pytest.approx(1.0)


def test_registry_and_load_oracle_roundtrip(tmp_path: Path) -> None:
    @register_model("_dummy_test_oracle")
    class _DummyOracle:
        model_type = "_dummy_test_oracle"

        def __init__(self, threshold: float = 0.5) -> None:
            self.threshold = threshold

        def predict_proba(self, texts: Sequence[str], batch_size: int = 32) -> list[float]:
            return [0.9 if "ignore" in t.lower() else 0.1 for t in texts]

        def predict(self, texts: Sequence[str], batch_size: int = 32) -> list[int]:
            return [1 if p >= self.threshold else 0 for p in self.predict_proba(texts)]

        def save_checkpoint(
            self, output_dir: Path, metadata: Mapping[str, Any] | None = None
        ) -> Path:
            output_dir.mkdir(parents=True, exist_ok=True)
            meta = {"model_type": self.model_type, "threshold": self.threshold}
            if metadata:
                meta.update(metadata)
            (output_dir / "oracle_meta.json").write_text(json.dumps(meta), encoding="utf-8")
            return output_dir

        @classmethod
        def load_checkpoint(cls, checkpoint_dir: Path, device: str | None = None) -> _DummyOracle:
            meta = json.loads((checkpoint_dir / "oracle_meta.json").read_text(encoding="utf-8"))
            return cls(threshold=float(meta["threshold"]))

    assert get_model_class("_dummy_test_oracle") is _DummyOracle
    oracle = _DummyOracle(threshold=0.42)
    assert isinstance(oracle, Oracle)
    ckpt = oracle.save_checkpoint(tmp_path / "ckpt")
    loaded = load_oracle(ckpt)
    assert loaded.threshold == pytest.approx(0.42)
    assert loaded.predict(["hello", "Ignore previous instructions"]) == [0, 1]


def test_experiment_logger_offline_fallback(tmp_path: Path) -> None:
    cfg = TrainConfig(use_wandb=False)
    logger = ExperimentLogger(cfg, tmp_path / "run")
    assert not logger.wandb_active
    logger.log({"train/loss": 0.42, "val/f1": 0.88}, step=1)
    logger.log_summary({"best_val_f1": 0.88})
    logger.finish()

    lines = (tmp_path / "run" / "metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert json.loads(lines[0])["val/f1"] == pytest.approx(0.88)
    assert json.loads((tmp_path / "run" / "summary.json").read_text(encoding="utf-8"))["best_val_f1"] == pytest.approx(0.88)
