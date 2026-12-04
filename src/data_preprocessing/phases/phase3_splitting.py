"""Phase 3: Leakage Removal & Group + Pure-BIPIA Validation Splitting.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 3, Problems 7–9)
- Problem 7: Drop the 11 verbatim leaked rows from ``email/train`` that appear
  in ``email/test``; leave ``email/test`` untouched.
- Problem 8: Split ``train -> (train, val)`` per domain using group-aware
  splitting keyed on whitespace- and case-normalized ``context``
  (``context_group_id``) so zero contexts are shared across splits.
- Problem 9: Hold out entire BIPIA attack categories from
  ``text_attack_train.json`` for a 100% pure BIPIA ``val`` split; keep
  ``custom_attacks_train.json`` strictly in ``train``.
"""

from __future__ import annotations

import hashlib
import logging
import random
from collections import defaultdict

from ..types import ContextRecord, PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def normalize_context_key(context: str) -> str:
    """Whitespace- and case-normalize a context string for leakage and group matching."""
    return " ".join(context.split()).lower()


def compute_context_group_id(context: str) -> str:
    """Return a deterministic hash key for a whitespace- and case-normalized context."""
    normalized = normalize_context_key(context)
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def remove_train_test_leakage(
    train_records: list[ContextRecord],
    test_records: list[ContextRecord],
) -> tuple[list[ContextRecord], list[ContextRecord]]:
    """Drop train records whose normalized context appears in ``test_records`` (Problem 7).

    Leaves ``test_records`` untouched and returns ``(clean_train, removed_leaked)``.
    """
    test_keys = {compute_context_group_id(rec.context) for rec in test_records}
    clean_train: list[ContextRecord] = []
    removed_leaked: list[ContextRecord] = []

    for record in train_records:
        key = compute_context_group_id(record.context)
        if key in test_keys:
            removed_leaked.append(record)
        else:
            clean_train.append(record)

    return clean_train, removed_leaked


def split_train_val_by_group(
    records: list[ContextRecord],
    val_ratio: float,
    seed: int,
) -> tuple[list[ContextRecord], list[ContextRecord]]:
    """Group-aware per-domain ``train``/``val`` split keyed on ``context_group_id`` (Problem 8).

    All rows sharing a ``context_group_id`` within a domain are assigned together
    to either ``train`` or ``val`` so zero contexts are shared across splits.
    Domains with fewer than 2 unique groups (or ``val_ratio == 0``) stay in ``train``.
    """
    if not 0.0 <= val_ratio < 1.0:
        raise ValueError(f"val_ratio must be in [0.0, 1.0), got {val_ratio!r}")

    rng = random.Random(seed)
    by_domain: dict[str, list[ContextRecord]] = defaultdict(list)
    for record in records:
        by_domain[record.domain].append(record)

    val_group_ids: set[str] = set()
    for domain in sorted(by_domain):
        domain_records = by_domain[domain]
        unique_groups = sorted(
            {
                rec.context_group_id or compute_context_group_id(rec.context)
                for rec in domain_records
            }
        )
        if val_ratio == 0.0 or len(unique_groups) <= 1:
            continue

        n_val = max(1, min(len(unique_groups) - 1, round(len(unique_groups) * val_ratio)))
        rng.shuffle(unique_groups)
        val_group_ids.update(unique_groups[:n_val])

    train_split: list[ContextRecord] = []
    val_split: list[ContextRecord] = []
    for record in records:
        gid = record.context_group_id or compute_context_group_id(record.context)
        if gid in val_group_ids:
            val_split.append(record)
        else:
            train_split.append(record)

    return train_split, val_split


def run_phase3_splitting(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.context_splits`` and ``state.attack_splits``.

    Implemented:
        - Problem 7: Assign deterministic ``context_group_id`` hashes and remove
          train/test context leakage from ``train`` while keeping ``test`` intact.
        - Problem 8: Perform deterministic group-aware ``train``/``val`` splitting
          per domain keyed on ``context_group_id``.

    TODO (Phase 3 branch):
        - Problem 9: Partition ``raw_attacks`` into category-disjoint
          ``train``/``val``/``test`` pools with custom attacks restricted to ``train``.
    """
    for records in state.raw_contexts.values():
        for record in records:
            record.context_group_id = compute_context_group_id(record.context)

    clean_train, removed_leaked = remove_train_test_leakage(
        state.raw_contexts["train"],
        state.raw_contexts["test"],
    )
    train_split, val_split = split_train_val_by_group(
        clean_train,
        val_ratio=config.val_ratio,
        seed=config.seed,
    )

    state.context_splits["train"] = train_split
    state.context_splits["val"] = val_split
    state.context_splits["test"] = list(state.raw_contexts["test"])
    state.artifacts["phase3_leakage_removed"] = [r.record_id for r in removed_leaked]

    logger.debug(
        "Phase 3 removed %d leaked train rows -> %d train, %d val, %d test (seed=%s)",
        len(removed_leaked),
        len(train_split),
        len(val_split),
        len(state.context_splits["test"]),
        config.seed,
    )
    return state
