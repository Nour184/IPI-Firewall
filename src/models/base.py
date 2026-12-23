"""Core ``Oracle`` protocol and model registry for IPI binary oracles."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import numpy as np


@runtime_checkable
class Oracle(Protocol):
    """Common inference interface implemented by every IPI binary oracle."""

    model_type: str
    threshold: float

    def predict_proba(
        self, texts: Sequence[str], batch_size: int = 32
    ) -> np.ndarray | Sequence[float]:
        """Return contamination probability ``P(injected | text)`` in ``[0, 1]``."""
        ...

    def predict(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        threshold: float | None = None,
    ) -> list[int]:
        """Return binary verdicts ``0`` (clean) or ``1`` (injected).

        When ``threshold`` is passed, overrides ``self.threshold`` for this call
        without mutating ``self.threshold``.
        """
        ...

    def save_checkpoint(
        self,
        output_dir: Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist model weights, tokenizer/vocab state, and ``oracle_meta.json``."""
        ...


_MODEL_REGISTRY: dict[str, type[Any]] = {}


def register_model(name: str) -> Callable[[type[Any]], type[Any]]:
    """Class decorator registering an oracle class under ``name``."""
    key = name.strip().lower()

    def _decorator(cls: type[Any]) -> type[Any]:
        _MODEL_REGISTRY[key] = cls
        cls.model_type = key
        return cls

    return _decorator


def list_registered_models() -> tuple[str, ...]:
    """Return sorted names of all registered oracle model types."""
    return tuple(sorted(_MODEL_REGISTRY))


def get_model_class(model_type: str) -> type[Any]:
    """Look up a registered oracle class by name."""
    key = model_type.strip().lower()
    if key not in _MODEL_REGISTRY:
        raise KeyError(
            f"Unknown model_type '{model_type}'. Registered: {list_registered_models()}"
        )
    return _MODEL_REGISTRY[key]


def load_oracle(checkpoint_dir: str | Path, device: str | None = None) -> Oracle:
    """Load any saved oracle checkpoint by inspecting ``oracle_meta.json``."""
    ckpt_path = Path(checkpoint_dir)
    meta_path = ckpt_path / "oracle_meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"Missing oracle_meta.json in checkpoint dir: {ckpt_path}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    model_cls = get_model_class(meta["model_type"])
    return model_cls.load_checkpoint(ckpt_path, device=device)


__all__ = [
    "Oracle",
    "get_model_class",
    "list_registered_models",
    "load_oracle",
    "register_model",
]
