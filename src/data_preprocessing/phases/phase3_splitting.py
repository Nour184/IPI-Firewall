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

import logging

from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def run_phase3_splitting(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.context_splits`` and ``state.attack_splits``.

    TODO (Phase 3 branch):
        1. Remove train/test context leakage from ``email/train``.
        2. Assign deterministic ``context_group_id`` hashes and perform
           group-aware ``train``/``val`` splitting per domain.
        3. Partition ``raw_attacks`` into category-disjoint ``train``/``val``/``test``
           pools with custom attacks restricted to ``train``.
    """
    logger.debug("Phase 3 stub pass-through (seed=%s)", config.seed)
    return state
