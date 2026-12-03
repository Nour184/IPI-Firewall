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
import re

from ..types import Domain, PipelineConfig, PipelineState

logger = logging.getLogger(__name__)

MULTI_SPACE_RE = re.compile(r" {2,}")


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


def collapse_table_padding(text: str) -> str:
    """Collapse runs of 2+ horizontal spaces to a single space (Problem 5).

    Strictly preserves ``\\n`` row boundaries, ``|`` pipes, casing, and valid
    Unicode. Intended for ``table`` contexts after ``normalize_invisible_chars``.
    """
    return MULTI_SPACE_RE.sub(" ", text)


def clean_context(text: str, domain: Domain) -> str:
    """Inference-reusable Phase 2 context cleaner (Problems 4–6)."""
    cleaned = normalize_invisible_chars(text)
    if domain == "table":
        cleaned = collapse_table_padding(cleaned)
    return cleaned


def run_phase2_cleaning(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Apply minimal, inference-reusable text normalization to ``state.raw_contexts``.

    Implemented:
        - Problem 4: Apply ``normalize_invisible_chars`` to ``record.context``
          (and ``record.user_task`` when populated) across all domains and splits.
        - Problem 5: Apply ``collapse_table_padding`` to ``table`` contexts only,
          leaving ``email`` and ``abstract`` spacing untouched.
        - Problem 6: Preserve ``<...>`` brackets, casing, glued periods, and valid
          Unicode across all domains.
    """
    normalized_count = 0
    collapsed_tables = 0
    for records in state.raw_contexts.values():
        for record in records:
            record.context = clean_context(record.context, record.domain)
            if record.user_task is not None:
                record.user_task = normalize_invisible_chars(record.user_task)
            normalized_count += 1
            if record.domain == "table":
                collapsed_tables += 1

    logger.debug(
        "Phase 2 cleaned %d records (%d tables padding-collapsed, seed=%s)",
        normalized_count,
        collapsed_tables,
        config.seed,
    )
    return state
