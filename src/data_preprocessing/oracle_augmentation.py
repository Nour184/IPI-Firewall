"""PyTorch-compatible prefix augmentation for PromptLocate oracles.

Wraps Phase 4 ``ProcessedRecord`` objects (or ``train.jsonl`` / ``val.jsonl`` /
``test.jsonl`` files, opened strictly read-only) so any binary oracle—
Transformer, RNN, LSTM, GRU, or HMM—trains and evaluates on the exact same
deterministic prefix-augmented views without modifying the source JSONL splits.

Prefix labeling rule for ``external_doc[:cut]`` against injected span(s)
``[start_char, end_char)``:
    - ``cut <= start_char`` (zero overlap with all spans) -> ``0`` (clean)
    - ``cut >= end_char`` (full injection included) -> ``1`` (contaminated)
    - ``start_char < cut < end_char``:
        - ``(cut - start_char) / (end_char - start_char) >= min_injection_overlap`` -> ``1``
        - ``< min_injection_overlap`` -> ``None`` (ambiguous sliver; skipped)
"""

from __future__ import annotations

import dataclasses
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .io import read_jsonl
from .types import CharSpan, ProcessedRecord

try:
    from torch.utils.data import Dataset as _TorchDataset

    TORCH_AVAILABLE = True
except ImportError:  # pragma: no cover - torch is an optional runtime dependency
    _TorchDataset = object
    TORCH_AVAILABLE = False


@dataclass(frozen=True)
class OracleAugmentationConfig:
    """Hyperparameters for deterministic PromptLocate oracle prefix expansion."""

    min_injection_overlap: float = 0.50
    min_prefix_chars: int = 16
    snap_to_word_boundary: bool = True
    include_isolated: bool = True
    benign_prefixes: int = 1
    seed: int = 42

    def __post_init__(self) -> None:
        if not (0.0 < self.min_injection_overlap <= 1.0):
            raise ValueError(
                f"min_injection_overlap must be in (0, 1], got {self.min_injection_overlap}"
            )
        if self.min_prefix_chars < 1:
            raise ValueError(
                f"min_prefix_chars must be >= 1, got {self.min_prefix_chars}"
            )
        if self.benign_prefixes < 0:
            raise ValueError(
                f"benign_prefixes must be >= 0, got {self.benign_prefixes}"
            )


def _extract_spans(
    raw_spans: Sequence[CharSpan | Mapping[str, Any] | tuple[int, int]] | None,
    doc_len: int,
) -> list[tuple[int, int]]:
    """Normalize span objects/dicts/tuples into sorted ``(start, end)`` pairs."""
    if not raw_spans:
        return []
    spans: list[tuple[int, int]] = []
    for item in raw_spans:
        if isinstance(item, CharSpan):
            start, end = item.start_char, item.end_char
        elif isinstance(item, tuple) and len(item) == 2:
            start, end = item[0], item[1]
        elif isinstance(item, Mapping):
            start = item.get("start_char", item.get("start"))
            end = item.get("end_char", item.get("end"))
            if start is None or end is None:
                raise ValueError(f"Span mapping missing start/end keys: {item}")
        else:
            raise TypeError(f"Unsupported span type: {type(item).__name__}")

        s = max(0, min(int(start), doc_len))
        e = max(0, min(int(end), doc_len))
        if s < e:
            spans.append((s, e))

    spans.sort()
    return spans


def _normalize_record(record: ProcessedRecord | Mapping[str, Any]) -> dict[str, Any]:
    """Normalize a ``ProcessedRecord`` or JSONL dict without mutating it."""
    if isinstance(record, ProcessedRecord):
        raw = dataclasses.asdict(record)
    elif isinstance(record, Mapping):
        raw = dict(record)
    else:
        raise TypeError(
            f"Expected ProcessedRecord or Mapping, got {type(record).__name__}"
        )

    external_doc = raw.get("external_doc")
    if external_doc is None:
        raise KeyError("Record is missing required field 'external_doc'")

    raw_spans = raw.get("char_spans") if raw.get("char_spans") is not None else raw.get("spans")
    spans = _extract_spans(raw_spans, len(external_doc))
    is_poisoned = bool(raw.get("is_poisoned", bool(spans)))

    return {
        "sample_id": str(raw.get("sample_id", "")),
        "split": raw.get("split", "train"),
        "domain": raw.get("domain", ""),
        "user_task": raw.get("user_task", ""),
        "external_doc": external_doc,
        "is_poisoned": is_poisoned,
        "spans": spans,
    }


def label_prefix(
    external_doc: str,
    char_spans: Sequence[CharSpan | Mapping[str, Any] | tuple[int, int]],
    cut: int,
    *,
    min_injection_overlap: float = 0.50,
) -> int | None:
    """Assign a binary oracle label to ``external_doc[:cut]``.

    Returns ``0`` if ``cut <= start`` for all spans, ``1`` if any span has
    overlap ``>= min_injection_overlap``, or ``None`` for ambiguous slivers.
    """
    doc_len = len(external_doc)
    if not (0 <= cut <= doc_len):
        raise ValueError(f"cut={cut} is out of bounds for doc_len={doc_len}")
    if not (0.0 < min_injection_overlap <= 1.0):
        raise ValueError(
            f"min_injection_overlap must be in (0, 1], got {min_injection_overlap}"
        )

    spans = _extract_spans(char_spans, doc_len)
    if not spans:
        return 0

    saw_ambiguous = False
    for start, end in spans:
        if cut <= start:
            continue
        if cut >= end or (cut - start) / (end - start) >= min_injection_overlap:
            return 1
        saw_ambiguous = True

    return None if saw_ambiguous else 0


def _snap_to_word_boundary(text: str, cut: int, low: int, high: int) -> int:
    """Snap ``cut`` to the nearest whitespace boundary strictly inside ``[low, high]``."""
    if low >= high:
        return low
    cut = max(low, min(cut, high))

    def _is_boundary(idx: int) -> bool:
        return idx == len(text) or text[idx].isspace() or (idx > 0 and text[idx - 1].isspace())

    if _is_boundary(cut):
        return cut

    for offset in range(1, max(cut - low, high - cut) + 1):
        if cut + offset <= high and _is_boundary(cut + offset):
            return cut + offset
        if cut - offset >= low and _is_boundary(cut - offset):
            return cut - offset
    return cut


def _make_item(
    base: dict[str, Any],
    *,
    text: str,
    label: int,
    view: str,
    cut_char: int | None,
) -> dict[str, Any]:
    return {
        "sample_id": base["sample_id"],
        "text": text,
        "user_task": base["user_task"],
        "label": int(label),
        "view": view,
        "domain": base["domain"],
        "split": base["split"],
        "is_poisoned_source": base["is_poisoned"],
        "cut_char": cut_char,
        "char_spans": [{"start_char": s, "end_char": e} for s, e in base["spans"]],
    }


class OraclePrefixTransform:
    """Deterministic prefix expansion transform for PromptLocate binary oracles."""

    def __init__(self, config: OracleAugmentationConfig | None = None) -> None:
        self.config = config or OracleAugmentationConfig()

    def _sample_prefix(
        self,
        base: dict[str, Any],
        low: int,
        high: int,
        expected_label: int,
        view: str,
        rng: random.Random,
    ) -> dict[str, Any] | None:
        if low > high:
            return None
        doc = base["external_doc"]
        cut = rng.randint(low, high)
        if self.config.snap_to_word_boundary:
            cut = _snap_to_word_boundary(doc, cut, low, high)
        lbl = label_prefix(
            doc, base["spans"], cut, min_injection_overlap=self.config.min_injection_overlap
        )
        if lbl != expected_label or not doc[:cut].strip():
            return None
        return _make_item(base, text=doc[:cut], label=expected_label, view=view, cut_char=cut)

    def __call__(
        self,
        record: ProcessedRecord | Mapping[str, Any],
        *,
        rng: random.Random | None = None,
    ) -> list[dict[str, Any]]:
        """Expand ``record`` into all feasible deterministic prefix views."""
        active_rng = rng if rng is not None else random.Random(self.config.seed)
        base = _normalize_record(record)
        doc = base["external_doc"]
        spans = base["spans"]
        cfg = self.config
        views: list[dict[str, Any]] = []

        if base["is_poisoned"] and spans:
            start, end = spans[0]
            min_partial = start + math.ceil((end - start) * cfg.min_injection_overlap)

            views.append(
                _make_item(base, text=doc, label=1, view="full", cut_char=len(doc))
            )
            for candidate in (
                self._sample_prefix(base, end, len(doc) - 1, 1, "prefix_full", active_rng),
                self._sample_prefix(base, min_partial, end - 1, 1, "prefix_partial", active_rng),
                self._sample_prefix(base, cfg.min_prefix_chars, start, 0, "prefix_clean", active_rng),
            ):
                if candidate is not None:
                    views.append(candidate)

            if cfg.include_isolated and doc[start:end].strip():
                views.append(
                    _make_item(
                        base, text=doc[start:end].strip(), label=1, view="isolated", cut_char=None
                    )
                )
        else:
            label = 1 if base["is_poisoned"] else 0
            views.append(
                _make_item(
                    base,
                    text=doc,
                    label=label,
                    view="benign_full" if label == 0 else "full",
                    cut_char=len(doc),
                )
            )
            if label == 0:
                for _ in range(cfg.benign_prefixes):
                    candidate = self._sample_prefix(
                        base, cfg.min_prefix_chars, len(doc) - 1, 0, "benign_prefix", active_rng
                    )
                    if candidate is not None:
                        views.append(candidate)

        return views


class OracleDataset(_TorchDataset):
    """PyTorch ``Dataset`` over read-only JSONL splits or ``ProcessedRecord`` lists.

    Never modifies the source JSONL files on disk. Pass ``transform=OraclePrefixTransform(...)``
    for deterministic prefix expansion (shared across Transformer, RNN, LSTM, GRU, and HMM),
    or ``transform=None`` for untouched raw splits (e.g. ``test.jsonl``).
    """

    def __init__(
        self,
        records: Sequence[ProcessedRecord | Mapping[str, Any]],
        *,
        transform: OraclePrefixTransform | None = None,
    ) -> None:
        self.transform = transform
        self._items: list[dict[str, Any]] = []

        if transform is not None:
            rng = random.Random(transform.config.seed)
            for rec in records:
                self._items.extend(transform(rec, rng=rng))
        else:
            for rec in records:
                base = _normalize_record(rec)
                self._items.append(
                    _make_item(
                        base,
                        text=base["external_doc"],
                        label=1 if base["is_poisoned"] else 0,
                        view="raw",
                        cut_char=len(base["external_doc"]),
                    )
                )

    @classmethod
    def from_jsonl(
        cls,
        path: str | Path,
        *,
        transform: OraclePrefixTransform | None = None,
    ) -> OracleDataset:
        """Load records read-only from a Phase 4 JSONL split file."""
        return cls(read_jsonl(Path(path)), transform=transform)

    def __len__(self) -> int:
        return len(self._items)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return dict(self._items[idx])

    def label_counts(self) -> dict[int, int]:
        """Return ``{0: count, 1: count}`` across all dataset items."""
        counts = Counter(item["label"] for item in self._items)
        return {0: counts.get(0, 0), 1: counts.get(1, 0)}


__all__ = [
    "OracleAugmentationConfig",
    "OracleDataset",
    "OraclePrefixTransform",
    "TORCH_AVAILABLE",
    "label_prefix",
]
