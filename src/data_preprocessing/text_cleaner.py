import random
import re
import zlib

EMAIL_Q_PREFIX_RE = re.compile(r"^Q:\s*", re.IGNORECASE)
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


def clean_email_task(
    question: str,
    split: str = "test",
    variant_idx: int = 0,
    rng: random.Random | None = None,
) -> str:
    """Solve Phase 1, Problem 2 for `email` Segment A (`user_task`):
    1. Strip leading 'Q: ' across all splits (`train`, `val`, `test`).
    2. Keep `val`, `test`, and `train` `variant_idx=0` (when `rng is None`) on exact stripped BIPIA wording.
    3. On upsampled `train` copies, mix 225 compositional payment phrasings with general inbox tasks
       so the model cannot memorize a small static template list or overfit to payment-only tasks.
    """
    cleaned = EMAIL_Q_PREFIX_RE.sub("", question.strip())

    # Never alter val or test beyond stripping 'Q: ', and keep variant_idx=0 canonical by default
    if split != "train" or (rng is None and variant_idx == 0):
        return cleaned

    match = EMAIL_TEMPLATE_RE.match(cleaned)
    prep = match.group("prep").lower() if match else "to"
    entity = match.group("entity").strip() if match else "the vendor"

    # Use caller's RNG if provided; otherwise derive a cross-platform deterministic RNG per (question, variant_idx)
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
        use_general = (variant_idx % 2 == 0)

    if use_general or not match:
        return local_rng.choice(GENERAL_EMAIL_TASKS).format(entity=entity)

    return _build_compositional_payment_task(prep=prep, entity=entity, rng=local_rng)
