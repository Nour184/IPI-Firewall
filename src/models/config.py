"""Experiment configuration loaded from YAML/JSON files with CLI overrides."""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml


@dataclass
class TrainConfig:
    """Unified experiment configuration loaded from YAML/JSON in ``configs/``."""

    # Experiment identity
    run_name: str = "modernbert_base"
    model_type: str = "transformer"
    seed: int = 42

    # Data paths (Phase 4 JSONL splits — read-only)
    train_path: str = "dataset/processed/train.jsonl"
    val_path: str = "dataset/processed/val.jsonl"
    test_path: str = "dataset/processed/test.jsonl"
    output_dir: str = "checkpoints/modernbert_base"

    # Prefix augmentation (shared across all 5 models)
    use_prefix_augmentation: bool = True
    min_injection_overlap: float = 0.50
    min_prefix_chars: int = 16
    snap_to_word_boundary: bool = True
    include_isolated: bool = True
    benign_prefixes: int = 1

    # Model-specific hyperparameters
    pretrained_name: str = "answerdotai/ModernBERT-base"
    max_length: int = 1024
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.2
    glove_path: str | None = None
    vocab_max_size: int = 20000
    hmm_smoothing: float = 1.0
    hmm_min_token_freq: int = 2

    # Optimization (shared PyTorch trainer)
    epochs: int = 3
    batch_size: int = 16
    eval_batch_size: int = 32
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    warmup_ratio: float = 0.1
    max_grad_norm: float = 1.0
    grad_accum_steps: int = 1
    precision: str = "auto"  # "auto" (bf16 on A100, fp16 on T4, fp32 on CPU), "bf16", "fp16", "fp32"
    num_workers: int = 2

    # Tracking (W&B + local fallback)
    use_wandb: bool = True
    upload_checkpoint_to_wandb: bool = True
    wandb_project: str = "ipi-firewall"
    wandb_entity: str | None = None
    wandb_tags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)

    @classmethod
    def from_file(
        cls,
        path: str | Path,
        overrides: Mapping[str, Any] | None = None,
    ) -> TrainConfig:
        """Load a YAML or JSON config file and apply optional non-None overrides."""
        cfg_path = Path(path)
        text = cfg_path.read_text(encoding="utf-8")
        raw = json.loads(text) if cfg_path.suffix.lower() == ".json" else yaml.safe_load(text)
        if raw is None:
            raw = {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"Config file must define a mapping, got {type(raw).__name__}")

        valid_fields = {f.name for f in dataclasses.fields(cls)}
        merged: dict[str, Any] = dict(raw)
        if overrides:
            for key, value in overrides.items():
                if value is not None:
                    merged[key] = value

        unknown = set(merged) - valid_fields
        if unknown:
            raise ValueError(f"Unknown TrainConfig field(s): {sorted(unknown)}")
        return cls(**merged)


__all__ = ["TrainConfig"]
