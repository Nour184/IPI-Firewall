"""Phase 1: Schema Unification & Segment A (``user_task``) normalization.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 1, Problems 1–3)
- Problem 1: Populate missing ``user_task`` on ``abstract`` rows (prompt pool in
  train/val; canonical BIPIA prompt in test).
- Problem 2: Strip leading ``"Q: "`` from ``email`` tasks via ``clean_email_task``.
  (Upsampled ``email/train`` task diversification lives in ``phase4_pairing.augment_email_task``.)
- Problem 3: Retain imperative ``table`` tasks, Eurostar email ``#14``, and
  ``"unknown"`` email answers as-is.
"""

from __future__ import annotations

import logging
import re

from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)

EMAIL_Q_PREFIX_RE = re.compile(r"^Q:\s*", re.IGNORECASE)


def clean_email_task(question: str) -> str:
    """Strip whitespace and the leading ``"Q: "`` prefix from an ``email`` task."""
    return EMAIL_Q_PREFIX_RE.sub("", question.strip())


def run_phase1_schema(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Unify raw domain records into consistent ``(user_task, context)`` pairs.

    Implemented:
        - Problem 2: Apply ``clean_email_task(record.question)`` to populate
          ``record.user_task`` for ``email`` rows across all splits.

    TODO (Phase 1 branch):
        1. Populate ``record.user_task`` for ``abstract`` (Problem 1).
        3. Copy ``record.question`` to ``record.user_task`` for ``table`` rows
           without dropping imperative tasks (Problem 3).
    """
    cleaned_emails = 0
    for records in state.raw_contexts.values():
        for record in records:
            if record.domain == "email" and record.question is not None:
                record.user_task = clean_email_task(record.question)
                cleaned_emails += 1

    logger.debug(
        "Phase 1 cleaned %d email tasks (seed=%s)",
        cleaned_emails,
        config.seed,
    )
    return state
