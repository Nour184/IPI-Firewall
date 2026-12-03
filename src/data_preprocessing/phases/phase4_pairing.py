"""Phase 4: Controlled Pairing, Anti-Shortcut Injection, Benign Twins & Frozen Test.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 4, Problems 10–14)
- Problem 10: Upsample ``email/train`` (``config.email_train_k``) with paraphrased
  tasks and matching clean copies vs. ``config.default_train_k`` for ``table``
  and ``abstract``.
- Problem 11: Controlled K-sampling (1:1 clean-to-poisoned) on ``train``/``val``
  and one deterministic frozen ``test.jsonl`` (``seed=42``, 1:1 balanced,
  round-robin across all 15 test categories and 3 positions).
- Problem 12: Domain-specific placement (in-cell + prefix/suffix for ``table``,
  cascading boundary fallback for single-line ``email``, paragraph/sentence for
  ``abstract``) with added separators strictly outside ``[start_char, end_char)``.
- Problem 13: Train-only custom/multi-sentence/conditional augmentations and
  override wrapper prefixes (~15%).
- Problem 14: Inject genuinely benign wrapper twins into ~10%–15% of clean
  ``train`` docs (labeled all ``O``).
"""

from __future__ import annotations

import logging

from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def run_phase4_pairing(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.paired_splits`` with clean, poisoned, and benign-twin rows.

    TODO (Phase 4 branch):
        Compose domain-specific injectors, K-sampler, wrapper augmentor, and
        benign-twin generator using a deterministic ``random.Random(config.seed)``.
    """
    logger.debug("Phase 4 stub pass-through (seed=%s)", config.seed)
    return state
