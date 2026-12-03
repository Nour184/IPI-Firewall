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


def run_phase3_splitting(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.context_splits`` and ``state.attack_splits``.

    Implemented:
        - Problem 7: Assign deterministic ``context_group_id`` hashes and remove
          train/test context leakage from ``train`` while keeping ``test`` intact.

    TODO (Phase 3 branch):
        - Problem 8: Perform group-aware ``train``/``val`` splitting per domain
          keyed on ``context_group_id``.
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

    state.context_splits["train"] = clean_train
    state.context_splits["test"] = list(state.raw_contexts["test"])
    state.artifacts["phase3_leakage_removed"] = [r.record_id for r in removed_leaked]

    logger.debug(
        "Phase 3 removed %d leaked train rows (%d clean train, %d test, seed=%s)",
        len(removed_leaked),
        len(clean_train),
        len(state.context_splits["test"]),
        config.seed,
    )
    return state
