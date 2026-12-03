"""Phase 2: Minimal Text Normalization & False-Alarm Guardrails.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 2, Problems 4–6)
- Problem 4: Deterministically delete ``\\ufeff`` (BOM), convert ``\\xa0`` (NBSP)
  to ``" "``, and unify line breaks (``\\r\\n`` / ``\\r``) to ``\\n``.
- Problem 5: Collapse runs of 2+ horizontal spaces to a single space on ``table``
  contexts only while strictly preserving ``\\n`` line breaks. Leave ``email`` and
  ``abstract`` spacing untouched.
- Problem 6: Do NOT strip ``<...>`` email brackets, do NOT lowercase, do NOT
  strip valid Unicode (``•``, ``–``, ``£``), and do NOT run regex period-fixers.
"""

from __future__ import annotations

import logging

from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def run_phase2_cleaning(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Apply minimal, inference-reusable text normalization to ``state.raw_contexts``.

    TODO (Phase 2 branch):
        Implement pure helper functions (e.g., ``normalize_invisible_chars``,
        ``collapse_table_padding``) and apply them across ``state.raw_contexts``
        before any length-sensitive or splitting step.
    """
    logger.debug("Phase 2 stub pass-through (seed=%s)", config.seed)
    return state
