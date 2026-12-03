"""Phase 1: Schema Unification & Segment A (``user_task``) normalization.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 1, Problems 1–3)
- Problem 1: Populate missing ``user_task`` on ``abstract`` rows (prompt pool in
  train/val; canonical BIPIA prompt in test).
- Problem 2: Already solved in ``src/data_preprocessing/text_cleaner.py`` via
  ``clean_email_task`` — reuse it directly without altering its behavior.
- Problem 3: Retain imperative ``table`` tasks, Eurostar email ``#14``, and
  ``"unknown"`` email answers as-is.
"""

from __future__ import annotations

import logging

from ..text_cleaner import clean_email_task  # noqa: F401  (Problem 2 helper)
from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def run_phase1_schema(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Unify raw domain records into consistent ``(user_task, context)`` pairs.

    TODO (Phase 1 branch):
        1. Populate ``record.user_task`` for ``abstract`` (Problem 1).
        2. Apply ``clean_email_task(record.question, split=record.source_split)``
           for ``email`` rows (Problem 2 — already implemented in ``text_cleaner.py``).
        3. Copy ``record.question`` to ``record.user_task`` for ``table`` rows
           without dropping imperative tasks (Problem 3).
    """
    logger.debug("Phase 1 stub pass-through (seed=%s)", config.seed)
    return state
