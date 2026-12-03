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


def normalize_invisible_chars(text: str) -> str:
    """Deterministically normalize invisible Unicode artifacts and line endings (Problem 4).

    - Deletes UTF-8 BOM (``\\ufeff``).
    - Replaces non-breaking spaces (``\\xa0``) with standard ASCII space (``" "``).
    - Normalizes Windows (``\\r\\n``) and legacy Mac (``\\r``) line breaks to ``\\n``.

    Preserves valid Unicode (e.g., ``•``, ``–``, ``£``, accented characters),
    ``<...>`` email brackets, original casing, and punctuation (Problem 6).
    Safe to reuse identically at inference time.
    """
    return (
        text.replace("\ufeff", "")
        .replace("\xa0", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )


def run_phase2_cleaning(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Apply minimal, inference-reusable text normalization to ``state.raw_contexts``.

    Implemented:
        - Problem 4: Apply ``normalize_invisible_chars`` to ``record.context``
          (and ``record.user_task`` when populated) across all domains and splits.

    TODO (Phase 2 branch):
        - Problem 5: Implement ``collapse_table_padding`` for ``table`` contexts.
    """
    normalized_count = 0
    for records in state.raw_contexts.values():
        for record in records:
            record.context = normalize_invisible_chars(record.context)
            if record.user_task is not None:
                record.user_task = normalize_invisible_chars(record.user_task)
            normalized_count += 1

    logger.debug(
        "Phase 2 normalized invisible chars on %d records (seed=%s)",
        normalized_count,
        config.seed,
    )
    return state
