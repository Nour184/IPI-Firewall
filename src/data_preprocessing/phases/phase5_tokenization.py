"""Phase 5: Pair Tokenization (``max_length=1280``), BIO Alignment & Metadata.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 5, Problems 15–17)
- Problem 15: Tokenize ``(user_task, external_doc)`` with
  ``answerdotai/ModernBERT-base`` and ``max_length=1280`` (zero span truncation).
- Problem 16: Use fast-tokenizer ``sequence_ids`` to mask Segment A and special
  tokens with ``-100``; assign ``B-INJ`` (1) / ``I-INJ`` (2) only when the token's
  character overlap with ``[start_char, end_char)`` contains a non-whitespace
  character; omit ``token_type_ids`` for ModernBERT.
- Problem 17: Preserve rich per-sample metadata (``domain``, ``context_group_id``,
  ``is_poisoned``, ``char_spans``, ``attack_category``, ``attack_style``,
  ``injection_pos``) for class-weighted loss and stratified evaluation.
"""

from __future__ import annotations

import logging

from ..types import PipelineConfig, PipelineState

logger = logging.getLogger(__name__)


def run_phase5_tokenization(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.tokenized_splits`` with BIO-aligned ModernBERT inputs.

    TODO (Phase 5 branch):
        Load ``config.tokenizer_name``, align ``char_spans`` to subword tokens
        with non-whitespace overlap checks, and emit ``TokenizedRecord`` entries.
    """
    logger.debug(
        "Phase 5 stub pass-through (tokenizer=%s, max_length=%s)",
        config.tokenizer_name,
        config.max_length,
    )
    return state
