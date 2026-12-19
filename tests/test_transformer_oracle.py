"""Unit tests for TransformerOracle registration and config loading."""

from __future__ import annotations

from pathlib import Path

from models import (
    TrainConfig,
    TransformerOracle,
    get_model_class,
    list_registered_models,
)


def test_transformer_is_registered() -> None:
    assert "transformer" in list_registered_models()
    assert get_model_class("transformer") is TransformerOracle


def test_modernbert_base_yaml_loads_cleanly() -> None:
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "modernbert_base.yaml"
    cfg = TrainConfig.from_file(cfg_path)
    assert cfg.model_type == "transformer"
    assert cfg.pretrained_name == "answerdotai/ModernBERT-base"
    assert cfg.max_length == 1024
    assert cfg.use_prefix_augmentation is True
    assert cfg.min_injection_overlap == 0.50
