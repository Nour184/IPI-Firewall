"""Oracle model registry and shared training/evaluation utilities."""

from .base import (
    Oracle,
    get_model_class,
    list_registered_models,
    load_oracle,
    register_model,
)
from .config import TrainConfig
from .hmm import HMMOracle
from .metrics import compute_auroc, compute_binary_metrics, tune_threshold
from .tracking import ExperimentLogger
from .transformer import TransformerOracle

__all__ = [
    "ExperimentLogger",
    "HMMOracle",
    "Oracle",
    "TrainConfig",
    "TransformerOracle",
    "compute_auroc",
    "compute_binary_metrics",
    "get_model_class",
    "list_registered_models",
    "load_oracle",
    "register_model",
    "tune_threshold",
]
