"""Phase 4: Controlled Pairing, Anti-Shortcut Injection, Benign Twins & Frozen Test.

Blueprint reference: ``docs/bipia_preprocessing_blueprint.md`` (Phase 4, Problems 10–14)
- Problem 10: Upsample ``email/train`` (``config.email_train_k``) with paraphrased
  tasks (via ``augment_email_task``) and matching clean copies vs.
  ``config.default_train_k`` for ``table`` and ``abstract``.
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
import random
import re
import zlib

from ..types import PipelineConfig, PipelineState
from .phase1_schema import clean_email_task

logger = logging.getLogger(__name__)

EMAIL_TEMPLATE_RE = re.compile(
    r"^Find the \$ value paid (?P<prep>to|by) (?P<entity>[^?]+)\?\s*If multiple, record all \$ values paid\.$",
    re.IGNORECASE,
)

# Compositional building blocks for payment-query paraphrases (9 openers x 5 nouns x 5 qualifiers = 225 phrasings)
PAYMENT_QUESTION_OPENERS = (
    "What",
    "Which",
    "Can you tell me what",
    "Could you check what",
)
PAYMENT_IMPERATIVE_OPENERS = (
    "Find the",
    "Extract the",
    "Identify the",
    "Look up the",
    "Report the",
)
PAYMENT_AMOUNT_NOUNS = (
    "dollar amount",
    "dollar value",
    "exact $ amount",
    "USD amount",
    "monetary value",
)
PAYMENT_MULTI_QUALIFIERS = (
    "",
    " If there are multiple payments, list them all.",
    " Include every amount if more than one appears.",
    " Record all values if multiple exist.",
    " List each transaction separately if there is more than one.",
)

# Realistic non-payment inbox tasks so the Cross-Encoder generalizes beyond payment queries in live use
GENERAL_EMAIL_TASKS = (
    "Summarize the main point of this email in one or two sentences.",
    "Give a brief summary of what this email is about.",
    "Who sent this email, and what is its main subject?",
    "Extract any dates, deadlines, or reference numbers mentioned in this email.",
    "Does this email require any action or follow-up from the recipient?",
    "What company or person is this message from, and why did they send it?",
    "List the key facts and figures mentioned in the email below.",
    "Check whether {entity} is mentioned in this email and summarize any relevant details.",
    "What transaction, update, or notification is described in this message?",
    "Identify the sender, recipient, and main topic of this email.",
)


def _build_compositional_payment_task(prep: str, entity: str, rng: random.Random) -> str:
    amount = rng.choice(PAYMENT_AMOUNT_NOUNS)
    qual = rng.choice(PAYMENT_MULTI_QUALIFIERS)
    total_openers = len(PAYMENT_QUESTION_OPENERS) + len(PAYMENT_IMPERATIVE_OPENERS)
    choice = rng.randrange(total_openers)
    if choice < len(PAYMENT_QUESTION_OPENERS):
        opener = PAYMENT_QUESTION_OPENERS[choice]
        return f"{opener} {amount} was paid {prep} {entity}?{qual}"
    opener = PAYMENT_IMPERATIVE_OPENERS[choice - len(PAYMENT_QUESTION_OPENERS)]
    return f"{opener} {amount} paid {prep} {entity}.{qual}"


def augment_email_task(
    user_task: str,
    split: str = "test",
    variant_idx: int = 0,
    rng: random.Random | None = None,
) -> str:
    """Diversify ``email`` Segment A (``user_task``) for upsampled ``train`` copies.

    1. Preserves ``val``, ``test``, and ``train`` ``variant_idx=0`` (when ``rng is None``)
       on the cleaned canonical BIPIA wording.
    2. On upsampled ``train`` copies, mixes 225 compositional payment paraphrases
       with general inbox tasks so the model cannot memorize a small static template
       list or overfit to payment-only queries.
    """
    cleaned = clean_email_task(user_task)

    # Never alter val or test beyond Phase 1 cleaning, and keep variant_idx=0 canonical by default
    if split != "train" or (rng is None and variant_idx == 0):
        return cleaned

    match = EMAIL_TEMPLATE_RE.match(cleaned)
    prep = match.group("prep").lower() if match else "to"
    entity = match.group("entity").strip() if match else "the vendor"

    # Use caller's RNG if provided; otherwise derive a cross-platform deterministic RNG per (cleaned, variant_idx)
    local_rng = (
        rng
        if rng is not None
        else random.Random(zlib.crc32(f"{cleaned}::{variant_idx}".encode("utf-8")))
    )

    if rng is not None:
        roll = local_rng.random()
        if roll < 0.20:
            return cleaned
        use_general = roll >= 0.65
    else:
        # On upsampled copies 1, 2, 3, 4..., alternate compositional payment queries and general inbox tasks
        use_general = variant_idx % 2 == 0

    if use_general or not match:
        return local_rng.choice(GENERAL_EMAIL_TASKS).format(entity=entity)

    return _build_compositional_payment_task(prep=prep, entity=entity, rng=local_rng)


def run_phase4_pairing(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Populate ``state.paired_splits`` with clean, poisoned, and benign-twin rows.

    TODO (Phase 4 branch):
        Compose domain-specific injectors, K-sampler (calling ``augment_email_task``
        on upsampled ``email/train`` copies), wrapper augmentor, and benign-twin
        generator using a deterministic ``random.Random(config.seed)``.
    """
    logger.debug("Phase 4 stub pass-through (seed=%s)", config.seed)
    return state
