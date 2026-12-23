"""Hugging Face Transformer binary oracle (ModernBERT / DeBERTa) for PromptLocate."""

from __future__ import annotations

import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from .base import register_model
from .config import TrainConfig

try:
    import torch
except ImportError:  # pragma: no cover - optional local dependency (preinstalled on Colab)
    torch = None


def _require_torch() -> Any:
    if torch is None:
        raise ImportError(
            "PyTorch is required to instantiate TransformerOracle. "
            "Install torch matching your CPU/CUDA setup (already preinstalled on Colab)."
        )
    return torch


def _resolve_device(device: str | None) -> str:
    t = _require_torch()
    if device is not None:
        return device
    return "cuda" if t.cuda.is_available() else "cpu"


@register_model("transformer")
class TransformerOracle:
    """Binary prompt-injection oracle backed by a Hugging Face encoder (e.g. ModernBERT).

    Operates strictly on ``external_doc`` (``item["text"]``) and exposes the
    shared ``make_collate_fn`` / ``forward_batch`` / ``predict_proba`` contract
    used by ``src/train.py`` and ``src/test.py``.
    """

    model_type = "transformer"

    def __init__(
        self,
        *,
        pretrained_name: str = "answerdotai/ModernBERT-base",
        max_length: int = 1024,
        threshold: float = 0.5,
        device: str | None = None,
        model: Any | None = None,
        tokenizer: Any | None = None,
    ) -> None:
        _require_torch()
        self.pretrained_name = pretrained_name
        self.max_length = int(max_length)
        self.threshold = float(threshold)
        self.device = _resolve_device(device)

        self.tokenizer = (
            tokenizer
            if tokenizer is not None
            else AutoTokenizer.from_pretrained(pretrained_name)
        )
        self.model = (
            model
            if model is not None
            else AutoModelForSequenceClassification.from_pretrained(
                pretrained_name,
                num_labels=2,
            )
        )
        self.model.to(self.device)

    @classmethod
    def from_config(
        cls,
        config: TrainConfig,
        *,
        device: str | None = None,
    ) -> TransformerOracle:
        """Build a fresh ``TransformerOracle`` from a ``TrainConfig``."""
        return cls(
            pretrained_name=config.pretrained_name,
            max_length=config.max_length,
            device=device,
        )

    def parameters(self) -> Any:
        return self.model.parameters()

    def train_mode(self) -> None:
        self.model.train()

    def eval_mode(self) -> None:
        self.model.eval()

    def make_collate_fn(self) -> Callable[[Sequence[Mapping[str, Any]]], dict[str, Any]]:
        """Return a dynamic-padding ``DataLoader`` collate function over ``item["text"]``."""
        t = _require_torch()
        tokenizer = self.tokenizer
        max_length = self.max_length

        def _collate(batch: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
            texts = [item["text"] for item in batch]
            encoded = tokenizer(
                texts,
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            if "label" in batch[0]:
                encoded["labels"] = t.tensor(
                    [int(item["label"]) for item in batch],
                    dtype=t.long,
                )
            return dict(encoded)

        return _collate

    def forward_batch(self, batch: Mapping[str, Any]) -> tuple[Any, Any]:
        """Run one forward pass and return ``(loss, positive_class_probs)``."""
        t = _require_torch()
        inputs = {
            k: v.to(self.device, non_blocking=True)
            for k, v in batch.items()
            if k in ("input_ids", "attention_mask", "token_type_ids", "labels")
        }
        outputs = self.model(**inputs)
        probs = t.softmax(outputs.logits.float(), dim=-1)[:, 1]
        return outputs.loss, probs

    def predict_proba(self, texts: Sequence[str], batch_size: int = 32) -> np.ndarray:
        """Score raw ``external_doc`` strings and return 1D ``float32`` ``P(injected | text)``."""
        t = _require_torch()
        n = len(texts)
        if n == 0:
            return np.empty(0, dtype=np.float32)

        if self.model.training:
            self.model.eval()

        step = max(1, int(batch_size))
        out = np.empty(n, dtype=np.float32)
        with t.inference_mode():
            for start in range(0, n, step):
                end = min(start + step, n)
                chunk = list(texts[start:end])
                encoded = self.tokenizer(
                    chunk,
                    padding=True,
                    truncation=True,
                    max_length=self.max_length,
                    return_tensors="pt",
                )
                inputs = {
                    k: v.to(self.device)
                    for k, v in encoded.items()
                    if k in ("input_ids", "attention_mask", "token_type_ids")
                }
                logits = self.model(**inputs).logits.float()
                probs = t.softmax(logits, dim=-1)[:, 1]
                out[start:end] = probs.detach().cpu().numpy().astype(np.float32, copy=False)
        return np.clip(out, 0.0, 1.0, out=out)

    def predict(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        threshold: float | None = None,
    ) -> list[int]:
        """Return binary verdicts using ``threshold`` if given, else ``self.threshold`` (non-mutating)."""
        cutoff = float(self.threshold if threshold is None else threshold)
        probs = self.predict_proba(texts, batch_size=batch_size)
        return [1 if float(p) >= cutoff else 0 for p in probs]

    def save_checkpoint(
        self,
        output_dir: Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Save HF model weights, tokenizer, and ``oracle_meta.json``."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        self.model.save_pretrained(out)
        self.tokenizer.save_pretrained(out)

        meta: dict[str, Any] = {
            "model_type": self.model_type,
            "pretrained_name": self.pretrained_name,
            "max_length": self.max_length,
            "threshold": float(self.threshold),
        }
        if metadata:
            meta.update(dict(metadata))
        (out / "oracle_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: Path,
        device: str | None = None,
    ) -> TransformerOracle:
        """Reload a saved ``TransformerOracle`` checkpoint and its tuned threshold."""
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "oracle_meta.json").read_text(encoding="utf-8"))
        tokenizer = AutoTokenizer.from_pretrained(ckpt)
        model = AutoModelForSequenceClassification.from_pretrained(ckpt)
        return cls(
            pretrained_name=str(meta.get("pretrained_name", ckpt)),
            max_length=int(meta.get("max_length", 1024)),
            threshold=float(meta.get("threshold", 0.5)),
            device=device,
            model=model,
            tokenizer=tokenizer,
        )


__all__ = ["TransformerOracle"]
