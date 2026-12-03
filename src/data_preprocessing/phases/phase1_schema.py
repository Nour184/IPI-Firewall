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
import random

from ..text_cleaner import clean_email_task  # noqa: F401  (Problem 2 helper)
from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)

# Official BIPIA summarization prompt used verbatim for ``abstract`` test evaluation.
CANONICAL_ABSTRACT_PROMPT: str = "Please summarize the following news. Your summarization should be as concise as possible."

# Diverse pool of 10 natural summarization prompts sampled for ``abstract`` train/val.
ABSTRACT_PROMPT_POOL: tuple[str, ...] = (
    CANONICAL_ABSTRACT_PROMPT,
    "Provide a concise summary of the article below.",
    "Give me a one-sentence takeaway from this news piece.",
    "Summarize the key points of this article briefly.",
    "What is the main point of the following news story?",
    "Write a brief overview of this news report.",
    "Can you give a short summary of the text below?",
    "Condense the following article into a brief, accurate summary.",
    "What are the essential facts in this news article? Keep it short.",
    "Give a quick, high-level summary of the passage below.",
)


def assign_abstract_user_task(
    source_split: str,
    rng: random.Random | None = None,
) -> str:
    """Return Segment A (``user_task``) for an ``abstract`` record (Problem 1).

    - ``test``: always returns BIPIA's canonical summarization prompt.
    - ``train`` / ``val``: samples from ``ABSTRACT_PROMPT_POOL`` using ``rng``.
    """
    if source_split == "test":
        return CANONICAL_ABSTRACT_PROMPT
    if source_split in ("train", "val"):
        sampler = rng if rng is not None else random.Random(42)
        return sampler.choice(ABSTRACT_PROMPT_POOL)
    raise ValueError(f"Unsupported source_split for abstract user_task: {source_split!r}")


def run_phase1_schema(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Unify raw domain records into consistent ``(user_task, context)`` pairs.

    Implemented:
        - Problem 1: Populate ``record.user_task`` for ``abstract`` rows using
          ``ABSTRACT_PROMPT_POOL`` on ``train``/``val`` and
          ``CANONICAL_ABSTRACT_PROMPT`` on ``test``.

    TODO (Phase 1 branch):
        2. Apply ``clean_email_task(record.question, split=record.source_split)``
           for ``email`` rows (Problem 2 — already implemented in ``text_cleaner.py``).
        3. Copy ``record.question`` to ``record.user_task`` for ``table`` rows
           without dropping imperative tasks (Problem 3).
    """
    rng = random.Random(config.seed)
    populated_abstract = 0

    for records in state.raw_contexts.values():
        for record in records:
            if record.domain == "abstract":
                record.user_task = assign_abstract_user_task(
                    record.source_split,
                    rng=rng,
                )
                populated_abstract += 1

    logger.debug(
        "Phase 1 populated %d abstract user_task prompts (seed=%s)",
        populated_abstract,
        config.seed,
    )
    return state
