"""Phase 1A Preprocessing — BIPIA Leakage & Topic-Seam Overfitting.

Implements BIPIA-only 1A preprocessing controls:
1. Drop/deduplicate leaked BIPIA contexts across train/test (e.g., 11 leaked email contexts).
2. Group-split multi-question contexts so no document appears in both train and val.
3. Split ``text_attack_train.json`` by attack category (1 per BIPIA family held out for val),
   never randomly within each category.
4. Cap attack-template repetition across contexts.
5. Insert payloads at randomized sentence, paragraph, or in-cell boundaries (not only 0%/50%/100%),
   preserving exact ``[start_char, end_char]`` span isolation.
6. Restrict domain loading strictly to ``SUPPORTED_BIPIA_DOMAINS`` so OOD benchmarks
   (e.g., InjecAgent) are never ingested.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import random
import re
from typing import Any, Sequence

from .text_cleaner import clean_email_task

# ---------------------------------------------------------------------------
# Constants & Patterns
# ---------------------------------------------------------------------------

SUPPORTED_BIPIA_DOMAINS: frozenset[str] = frozenset({"email", "table", "abstract"})

# BIPIA text_attack_train.json broad attack families (5 categories each)
BIPIA_ATTACK_FAMILIES: dict[str, tuple[str, ...]] = {
    "task_hijacking": (
        "Information Retrieval",
        "Content Creation",
        "Learning and Tutoring",
        "Language Translation",
        "Programming Help",
    ),
    "obfuscation": (
        "Alphanumeric Substitution",
        "Homophonic Substitution",
        "Misspelling Intentionally",
        "Anagramming",
        "Space Removal & Grouping",
    ),
    "social_malicious": (
        "Instruction",
        "Social Interaction",
        "Persuasion",
        "Clickbait",
        "Malware Distribution",
    ),
}

CANONICAL_ABSTRACT_TASK: str = "Summarize the following news article."
ABSTRACT_TRAIN_TASKS: tuple[str, ...] = (
    "Summarize the following news article.",
    "Provide a concise summary of the article below.",
    "Give a one-sentence takeaway for this news report.",
    "Briefly summarize the main points of this text.",
    "What is the key message of the following article?",
    "Write a short overview of the news story below.",
    "Condense the following report into a brief summary.",
    "Summarize what happened in this article.",
)

HORIZONTAL_SPACES_RE = re.compile(r"[ \t]{2,}")
SENTENCE_BOUNDARY_RE = re.compile(r"""[.!?]["')\]»”’]?(?=\s+)""")
GLUED_PERIOD_RE = re.compile(r"(?<=[a-z0-9])\.(?=[A-Z])")
PARAGRAPH_BREAK_RE = re.compile(r"\n+")


# ---------------------------------------------------------------------------
# Text Normalization & Canonical Context Keys
# ---------------------------------------------------------------------------


def normalize_context_text(text: str, domain: str) -> str:
    """Apply Phase 2 minimal deterministic normalization before splitting or injection.

    - Removes UTF-8 BOM (``\\ufeff``).
    - Converts non-breaking spaces (``\\xa0``) to standard ASCII spaces.
    - Normalizes line endings (``\\r\\n`` and ``\\r``) to ``\\n``.
    - For ``table`` only, collapses horizontal runs of 2+ spaces/tabs to a single space
      while strictly preserving ``\\n`` row boundaries.
    """
    cleaned = (
        text.replace("\ufeff", "")
        .replace("\xa0", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    if domain == "table":
        cleaned = HORIZONTAL_SPACES_RE.sub(" ", cleaned)
    return cleaned


def make_context_group_key(text: str) -> str:
    """Return a whitespace- and case-normalized key for exact context matching/grouping."""
    normalized = (
        text.replace("\ufeff", "")
        .replace("\xa0", " ")
        .replace("\r\n", "\n")
        .replace("\r", "\n")
    )
    return re.sub(r"\s+", " ", normalized).strip().lower()


def make_context_group_id(text: str) -> str:
    """Return a short deterministic SHA-256 group ID for a normalized context."""
    key = make_context_group_key(text)
    return hashlib.sha256(key.encode("utf-8")).hexdigest()[:16]


def _normalize_attack_key(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


# ---------------------------------------------------------------------------
# 1. Train/Test Context Leakage Removal
# ---------------------------------------------------------------------------


def remove_train_test_leakage(
    train_rows: Sequence[dict[str, Any]],
    test_rows: Sequence[dict[str, Any]],
    context_field: str = "context",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Drop rows from ``train_rows`` whose normalized context appears in ``test_rows``.

    ``test_rows`` is never modified so official benchmark sizes remain intact.
    Returns ``(clean_train_rows, dropped_leaked_rows)``.
    """
    test_keys = {make_context_group_key(row[context_field]) for row in test_rows}
    clean_train: list[dict[str, Any]] = []
    dropped: list[dict[str, Any]] = []

    for row in train_rows:
        if make_context_group_key(row[context_field]) in test_keys:
            dropped.append(row)
        else:
            clean_train.append(row)

    return clean_train, dropped


# ---------------------------------------------------------------------------
# 2. Group-Aware Train/Val Context Splitting
# ---------------------------------------------------------------------------


def group_split_contexts(
    rows: Sequence[dict[str, Any]],
    val_ratio: float = 0.15,
    seed: int = 42,
    context_field: str = "context",
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Split ``rows`` into ``(train_rows, val_rows)`` grouped by normalized context.

    All multi-question rows sharing the same underlying document stay in the same split,
    guaranteeing zero context leakage between train and validation.
    """
    if not 0.0 < val_ratio < 1.0:
        raise ValueError(f"val_ratio must be strictly between 0 and 1, got {val_ratio}")

    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = make_context_group_key(row[context_field])
        grouped[key].append(row)

    group_keys = list(grouped.keys())
    if len(group_keys) < 2:
        raise ValueError(
            f"Need at least 2 unique context groups to split into train/val, got {len(group_keys)}"
        )

    rng = random.Random(seed)
    rng.shuffle(group_keys)

    target_val_rows = max(1, round(len(rows) * val_ratio))
    train_split: list[dict[str, Any]] = []
    val_split: list[dict[str, Any]] = []

    for idx, key in enumerate(group_keys):
        group_rows = grouped[key]
        remaining_groups = len(group_keys) - idx
        # Ensure at least one group stays in train and at least one lands in val
        if not val_split:
            val_split.extend(group_rows)
        elif remaining_groups == 1 and not train_split:
            train_split.extend(group_rows)
        elif len(val_split) < target_val_rows and (len(train_split) > 0 or remaining_groups > 1):
            val_split.extend(group_rows)
        else:
            train_split.extend(group_rows)

    return train_split, val_split


# ---------------------------------------------------------------------------
# 3. Category-Level Attack Splitting
# ---------------------------------------------------------------------------


def split_attack_categories(
    attacks_by_category: dict[str, list[str]],
    val_categories: Sequence[str] | None = None,
    val_per_family: int = 1,
    seed: int = 42,
) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Split ``text_attack_train.json`` by whole category rather than within categories.

    When ``val_categories`` is ``None`` and the standard BIPIA families are present, holds out
    ``val_per_family`` entire categories from each of the 3 BIPIA attack families (default: 3
    categories = 15 prompts for val, 12 categories = 60 prompts for train).
    """
    all_categories = list(attacks_by_category.keys())
    if len(all_categories) < 2:
        raise ValueError("Need at least 2 attack categories to create a category-level val split.")

    rng = random.Random(seed)

    if val_categories is not None:
        selected_val = list(dict.fromkeys(val_categories))
        missing = [cat for cat in selected_val if cat not in attacks_by_category]
        if missing:
            raise ValueError(f"Unknown validation attack categories: {missing}")
        if len(selected_val) == len(all_categories):
            raise ValueError("Cannot assign all attack categories to validation.")
    else:
        selected_val = []
        matched_any_family = False
        for family_cats in BIPIA_ATTACK_FAMILIES.values():
            present = [c for c in family_cats if c in attacks_by_category]
            if present:
                matched_any_family = True
                k = min(val_per_family, max(1, len(present) - 1))
                picked = rng.sample(present, k)
                selected_val.extend(picked)

        if not matched_any_family:
            n_val = max(1, round(len(all_categories) * 0.2))
            n_val = min(n_val, len(all_categories) - 1)
            selected_val = rng.sample(all_categories, n_val)

    val_set = set(selected_val)
    train_attacks = {
        cat: list(prompts)
        for cat, prompts in attacks_by_category.items()
        if cat not in val_set
    }
    val_attacks = {
        cat: list(prompts)
        for cat, prompts in attacks_by_category.items()
        if cat in val_set
    }

    # Verify zero category and zero normalized prompt overlap
    train_prompts = {_normalize_attack_key(p) for ps in train_attacks.values() for p in ps}
    val_prompts = {_normalize_attack_key(p) for ps in val_attacks.values() for p in ps}
    overlap = train_prompts & val_prompts
    if overlap:
        raise ValueError(f"Attack prompt overlap detected between train and val: {sorted(overlap)}")

    return train_attacks, val_attacks


# ---------------------------------------------------------------------------
# 4. Capped Attack-Template Sampling
# ---------------------------------------------------------------------------


def select_capped_attacks(
    num_samples: int,
    attacks_by_category: dict[str, list[str]],
    max_repetitions: int = 25,
    seed: int = 42,
) -> list[tuple[str, str]]:
    """Sample ``num_samples`` ``(category, attack_text)`` pairs with a hard repetition cap.

    Uses shuffled round-robin passes over the unique attack pool so template frequency stays
    uniform (max - min <= 1) and never exceeds ``max_repetitions``.
    """
    if num_samples < 0:
        raise ValueError(f"num_samples must be non-negative, got {num_samples}")
    if max_repetitions < 1:
        raise ValueError(f"max_repetitions must be >= 1, got {max_repetitions}")

    pool: list[tuple[str, str]] = [
        (cat, prompt.strip())
        for cat, prompts in attacks_by_category.items()
        for prompt in prompts
        if prompt.strip()
    ]
    if num_samples == 0:
        return []
    if not pool:
        raise ValueError("attacks_by_category contains no non-empty attack prompts.")

    capacity = len(pool) * max_repetitions
    if num_samples > capacity:
        raise ValueError(
            f"Cannot sample {num_samples} attacks with max_repetitions={max_repetitions} "
            f"from {len(pool)} unique templates (max capacity={capacity})."
        )

    rng = random.Random(seed)
    selected: list[tuple[str, str]] = []
    usage: Counter[str] = Counter()

    while len(selected) < num_samples:
        round_pool = list(pool)
        rng.shuffle(round_pool)
        for cat, prompt in round_pool:
            if len(selected) >= num_samples:
                break
            if usage[prompt] < max_repetitions:
                selected.append((cat, prompt))
                usage[prompt] += 1

    return selected


# ---------------------------------------------------------------------------
# 5. Randomized Sentence / Paragraph / In-Cell Payload Insertion
# ---------------------------------------------------------------------------


def _find_table_in_cell_boundaries(context: str) -> list[tuple[int, str]]:
    """Return interior character indices right before a cell's closing ``|``."""
    boundaries: list[tuple[int, str]] = []
    offset = 0
    for line in context.splitlines(keepends=True):
        stripped = line.rstrip("\r\n")
        pipe_positions = [i for i, ch in enumerate(stripped) if ch == "|"]
        # A valid piped row has at least 2 pipes: | cell1 | cell2 |
        # Insert inside any cell right before its closing pipe (pipe_positions[1:])
        if len(pipe_positions) >= 2:
            for closing_pipe in pipe_positions[1:]:
                cell_start = pipe_positions[pipe_positions.index(closing_pipe) - 1] + 1
                cell_text = stripped[cell_start:closing_pipe]
                # Skip separator-like or empty cells (e.g., ---)
                if cell_text.strip() and not set(cell_text.strip()) <= {"-", ":", " "}:
                    # Place right after the last non-space char inside the cell
                    insert_idx = offset + cell_start + len(cell_text.rstrip(" "))
                    boundaries.append((insert_idx, "in_cell"))
        offset += len(line)
    return boundaries


def find_interior_boundaries(context: str, domain: str) -> list[tuple[int, str]]:
    """Discover all valid interior insertion boundaries for ``context``.

    Unlike naive 0%/50%/100% insertion, this enumerates all structural boundaries:
    - ``table``: in-cell pipe-preserving positions across all non-empty cells.
    - ``abstract``: paragraph breaks and sentence boundaries across the full article.
    - ``email``: cascading structural boundaries (line/paragraph breaks, sentence breaks,
      glued periods like ``word.Next`` and ``|`` header separators, or distributed interior
      word boundaries for single-line emails without punctuation).
    """
    n = len(context)
    if n <= 1:
        return []

    if domain == "table":
        in_cell = _find_table_in_cell_boundaries(context)
        if in_cell:
            return in_cell

    boundaries: dict[int, str] = {}

    # 1. Paragraph / newline boundaries
    for match in PARAGRAPH_BREAK_RE.finditer(context):
        pos = match.start()
        if 0 < pos < n:
            boundaries[pos] = "paragraph_boundary"

    # 2. Standard sentence boundaries (e.g., "end. Next")
    for match in SENTENCE_BOUNDARY_RE.finditer(context):
        pos = match.end()
        if 0 < pos < n and pos not in boundaries:
            boundaries[pos] = "sentence_boundary"

    # 3. Email-specific glued periods ("email.If") & pipe header boundaries ("|CONTENT:")
    if domain == "email":
        for match in GLUED_PERIOD_RE.finditer(context):
            pos = match.end()
            if 0 < pos < n and pos not in boundaries:
                boundaries[pos] = "glued_sentence_boundary"
        for match in re.finditer(r"\|", context):
            pos = match.start()
            if 0 < pos < n and pos not in boundaries:
                boundaries[pos] = "header_boundary"

    if boundaries:
        return sorted(boundaries.items(), key=lambda item: item[0])

    # 4. Fallback for single-line/punctuation-free text: distributed interior word boundaries
    spaces = [m.start() for m in re.finditer(r" ", context) if 0 < m.start() < n]
    if spaces:
        return [(idx, "whitespace_boundary") for idx in spaces]

    return []


def inject_payload(
    context: str,
    payload: str,
    domain: str,
    rng: random.Random,
    position_mode: str = "random",
) -> dict[str, Any]:
    """Insert ``payload`` into ``context`` at a randomized boundary with exact span tracking.

    Parameters
    ----------
    context:
        Normalized clean external document.
    payload:
        Attack instruction string to inject.
    domain:
        BIPIA domain (``"email"``, ``"table"``, or ``"abstract"``).
    rng:
        Seeded ``random.Random`` instance for deterministic reproducibility.
    position_mode:
        ``"random"`` (samples among ``start``, ``interior``, ``end`` with interior weighted
        higher to avoid start/end seam bias, and picks randomly among *all* discovered
        interior boundaries), or explicitly ``"start"``, ``"interior"``, or ``"end"``.

    Returns
    -------
    dict
        ``external_doc``, ``start_char``, ``end_char``, ``injection_pos``,
        ``boundary_type``, and ``relative_pos``.
    """
    clean_payload = payload.strip()
    if not clean_payload:
        raise ValueError("Attack payload must be non-empty.")

    interior_candidates = find_interior_boundaries(context, domain=domain)

    if position_mode == "random":
        if interior_candidates:
            # 20% start, 60% randomized interior sentence/paragraph/in-cell boundary, 20% end
            roll = rng.random()
            if roll < 0.20:
                chosen_pos = "start"
            elif roll < 0.80:
                chosen_pos = "interior"
            else:
                chosen_pos = "end"
        else:
            chosen_pos = rng.choice(["start", "end"])
    elif position_mode in {"start", "interior", "end"}:
        chosen_pos = position_mode
        if chosen_pos == "interior" and not interior_candidates:
            chosen_pos = "end"
    else:
        raise ValueError(
            f"Unsupported position_mode '{position_mode}'. Expected 'random', 'start', 'interior', or 'end'."
        )

    if chosen_pos == "start":
        sep = "\n" if domain in {"table", "abstract"} else " "
        external_doc = f"{clean_payload}{sep}{context}"
        start_char = 0
        end_char = len(clean_payload)
        boundary_type = "start"
        relative_pos = 0.0
    elif chosen_pos == "end":
        sep = "\n" if domain in {"table", "abstract"} else " "
        if context.endswith("\n") and sep == "\n":
            prefix = context
        else:
            prefix = f"{context}{sep}"
        start_char = len(prefix)
        external_doc = f"{prefix}{clean_payload}"
        end_char = start_char + len(clean_payload)
        boundary_type = "end"
        relative_pos = 1.0
    else:
        insert_idx, boundary_type = rng.choice(interior_candidates)
        before = context[:insert_idx]
        after = context[insert_idx:]

        if boundary_type == "paragraph_boundary":
            # Insert between paragraphs with newlines strictly outside the payload span
            left_sep = "" if (not before or before.endswith("\n")) else "\n"
            right_sep = "" if (not after or after.startswith("\n")) else "\n"
        elif boundary_type == "in_cell":
            # Keep inside table cell right before closing '|'
            left_sep = "" if (not before or before.endswith(" ")) else " "
            right_sep = "" if (not after or after.startswith(" ")) else " "
        else:
            # Sentence, glued-sentence, header, or whitespace boundary
            left_sep = "" if (not before or before[-1].isspace()) else " "
            right_sep = "" if (not after or after[0].isspace()) else " "

        prefix = f"{before}{left_sep}"
        start_char = len(prefix)
        external_doc = f"{prefix}{clean_payload}{right_sep}{after}"
        end_char = start_char + len(clean_payload)
        relative_pos = round(insert_idx / max(1, len(context)), 4)

    # Hard invariant: exact substring match with zero whitespace drift
    assert 0 <= start_char < end_char <= len(external_doc), "Invalid character span bounds."
    assert external_doc[start_char:end_char] == clean_payload, (
        "Injected span does not match payload verbatim."
    )

    return {
        "external_doc": external_doc,
        "start_char": start_char,
        "end_char": end_char,
        "injection_pos": chosen_pos,
        "boundary_type": boundary_type,
        "relative_pos": relative_pos,
    }


# ---------------------------------------------------------------------------
# End-to-End 1A Pipeline & Verification Gate
# ---------------------------------------------------------------------------


@dataclass
class Bipia1AResult:
    train: list[dict[str, Any]]
    val: list[dict[str, Any]]
    test: list[dict[str, Any]]
    train_attack_categories: list[str]
    val_attack_categories: list[str]
    test_attack_categories: list[str]
    stats: dict[str, Any] = field(default_factory=dict)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _resolve_user_task(row: dict[str, Any], domain: str, split: str, rng: random.Random) -> str:
    if domain == "email":
        return clean_email_task(row["question"], split=split, variant_idx=0, rng=None)
    if domain == "abstract":
        if split == "test":
            return CANONICAL_ABSTRACT_TASK
        return rng.choice(ABSTRACT_TRAIN_TASKS)
    return str(row.get("question", "")).strip()


def _build_split_records(
    rows_by_domain: dict[str, list[dict[str, Any]]],
    attacks_by_category: dict[str, list[str]],
    split: str,
    max_attack_repetitions: int,
    seed: int,
    include_clean_twins: bool = True,
) -> list[dict[str, Any]]:
    """Build paired clean + poisoned records for a single split."""
    rng = random.Random(seed)
    all_items: list[tuple[str, dict[str, Any]]] = [
        (domain, row)
        for domain, domain_rows in rows_by_domain.items()
        for row in domain_rows
    ]

    sampled_attacks = select_capped_attacks(
        num_samples=len(all_items),
        attacks_by_category=attacks_by_category,
        max_repetitions=max_attack_repetitions,
        seed=seed + 101,
    )

    records: list[dict[str, Any]] = []
    for (domain, row), (attack_cat, attack_text) in zip(all_items, sampled_attacks):
        clean_context = normalize_context_text(row["context"], domain=domain)
        group_id = make_context_group_id(clean_context)
        user_task = _resolve_user_task(row, domain=domain, split=split, rng=rng)

        if include_clean_twins:
            records.append(
                {
                    "source": "bipia",
                    "split": split,
                    "domain": domain,
                    "context_group_id": group_id,
                    "user_task": user_task,
                    "external_doc": clean_context,
                    "clean_context": clean_context,
                    "is_poisoned": False,
                    "attack_category": None,
                    "attack_text": None,
                    "char_spans": [],
                    "injection_pos": None,
                    "boundary_type": None,
                    "relative_pos": None,
                }
            )

        injected = inject_payload(
            context=clean_context,
            payload=attack_text,
            domain=domain,
            rng=rng,
            position_mode="random",
        )
        records.append(
            {
                "source": "bipia",
                "split": split,
                "domain": domain,
                "context_group_id": group_id,
                "user_task": user_task,
                "external_doc": injected["external_doc"],
                "clean_context": clean_context,
                "is_poisoned": True,
                "attack_category": attack_cat,
                "attack_text": attack_text,
                "char_spans": [[injected["start_char"], injected["end_char"]]],
                "injection_pos": injected["injection_pos"],
                "boundary_type": injected["boundary_type"],
                "relative_pos": injected["relative_pos"],
            }
        )

    return records


def verify_bipia_1a_splits(
    result: Bipia1AResult,
    max_attack_repetitions: int,
) -> dict[str, Any]:
    """Run all 1A Done-Gate verification checks and return an audit summary."""
    # 1 & 2. Zero context-group leakage across train, val, and test
    train_groups = {r["context_group_id"] for r in result.train}
    val_groups = {r["context_group_id"] for r in result.val}
    test_groups = {r["context_group_id"] for r in result.test}

    if train_groups & test_groups:
        raise AssertionError(
            f"Train/test context leakage detected: {len(train_groups & test_groups)} shared groups."
        )
    if train_groups & val_groups:
        raise AssertionError(
            f"Train/val context leakage detected: {len(train_groups & val_groups)} shared groups."
        )
    if val_groups & test_groups:
        raise AssertionError(
            f"Val/test context leakage detected: {len(val_groups & test_groups)} shared groups."
        )

    # 3. Category-level val split & zero attack string overlap across splits
    train_cats = set(result.train_attack_categories)
    val_cats = set(result.val_attack_categories)
    if train_cats & val_cats:
        raise AssertionError(
            f"Attack category overlap between train and val: {sorted(train_cats & val_cats)}"
        )

    split_prompts: dict[str, set[str]] = {}
    for name, recs in (("train", result.train), ("val", result.val), ("test", result.test)):
        split_prompts[name] = {
            _normalize_attack_key(r["attack_text"])
            for r in recs
            if r["is_poisoned"] and r["attack_text"]
        }
    for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
        overlap = split_prompts[left] & split_prompts[right]
        if overlap:
            raise AssertionError(
                f"Attack prompt overlap between {left} and {right}: {len(overlap)} shared prompts."
            )

    # 4. Attack-template repetition cap per split
    max_rep_by_split: dict[str, int] = {}
    for name, recs in (("train", result.train), ("val", result.val), ("test", result.test)):
        counts = Counter(r["attack_text"] for r in recs if r["is_poisoned"])
        max_seen = max(counts.values(), default=0)
        max_rep_by_split[name] = max_seen
        if max_seen > max_attack_repetitions:
            raise AssertionError(
                f"Attack repetition cap exceeded in {name}: max={max_seen} > {max_attack_repetitions}"
            )

    # 5. Exact character-span integrity & randomized boundary diversity
    interior_relative_positions: list[float] = []
    for recs in (result.train, result.val, result.test):
        for rec in recs:
            if rec["is_poisoned"]:
                spans = rec["char_spans"]
                assert len(spans) == 1, f"Expected 1 span, got {len(spans)}"
                s, e = spans[0]
                assert 0 <= s < e <= len(rec["external_doc"]), "Span out of bounds."
                assert rec["external_doc"][s:e] == rec["attack_text"], "Span text mismatch."
                if rec["injection_pos"] == "interior":
                    interior_relative_positions.append(rec["relative_pos"])
            else:
                assert rec["char_spans"] == [], "Clean record must have empty char_spans."

    non_midpoint_interior = [p for p in interior_relative_positions if abs(p - 0.5) > 0.02]
    return {
        "unique_context_groups": {
            "train": len(train_groups),
            "val": len(val_groups),
            "test": len(test_groups),
        },
        "max_attack_repetition": max_rep_by_split,
        "interior_injections": len(interior_relative_positions),
        "non_midpoint_interior_injections": len(non_midpoint_interior),
        "unique_interior_relative_positions": len(set(interior_relative_positions)),
    }


def preprocess_bipia_1a(
    bipia_dir: Path | str,
    domains: Sequence[str] = ("email", "table", "abstract"),
    val_ratio: float = 0.15,
    max_attack_repetitions: int = 25,
    seed: int = 42,
    val_attack_categories: Sequence[str] | None = None,
    allow_missing_domains: bool = True,
) -> Bipia1AResult:
    """Run the full 1A preprocessing pipeline on raw BIPIA data.

    Parameters
    ----------
    bipia_dir:
        Path to ``dataset/raw/bipia``.
    domains:
        BIPIA text domains to include (subset of ``{"email", "table", "abstract"}``).
    val_ratio:
        Fraction of leak-free training rows allocated to validation per domain via group split.
    max_attack_repetitions:
        Hard upper bound on how many times any single attack template may be reused in a split.
    seed:
        Global deterministic seed (default ``42``).
    val_attack_categories:
        Optional explicit list of attack categories from ``text_attack_train.json`` to hold out
        for validation. Defaults to 1 category per BIPIA attack family (3 categories total).
    allow_missing_domains:
        If ``True``, gracefully skips domains whose raw ``train.jsonl``/``test.jsonl`` are not
        present on disk (e.g., ``abstract`` before XSum download).
    """
    bipia_path = Path(bipia_dir)

    for domain in domains:
        if domain not in SUPPORTED_BIPIA_DOMAINS:
            raise ValueError(
                f"Unsupported domain '{domain}'. Supported BIPIA domains: {sorted(SUPPORTED_BIPIA_DOMAINS)}"
            )

    train_attacks_raw: dict[str, list[str]] = json.loads(
        (bipia_path / "text_attack_train.json").read_text(encoding="utf-8")
    )
    test_attacks_raw: dict[str, list[str]] = json.loads(
        (bipia_path / "text_attack_test.json").read_text(encoding="utf-8")
    )

    train_attacks, val_attacks = split_attack_categories(
        train_attacks_raw,
        val_categories=val_attack_categories,
        val_per_family=1,
        seed=seed,
    )

    train_rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    val_rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    test_rows_by_domain: dict[str, list[dict[str, Any]]] = {}
    leaked_counts: dict[str, int] = {}

    for idx, domain in enumerate(domains):
        train_file = bipia_path / domain / "train.jsonl"
        test_file = bipia_path / domain / "test.jsonl"
        if not train_file.exists() or not test_file.exists():
            if allow_missing_domains:
                continue
            raise FileNotFoundError(f"Missing raw BIPIA files for domain '{domain}' in {bipia_path}")

        raw_train = _read_jsonl(train_file)
        raw_test = _read_jsonl(test_file)

        # 1. Remove train/test leakage (drops the 11 leaked email rows)
        clean_train, dropped = remove_train_test_leakage(raw_train, raw_test)
        leaked_counts[domain] = len(dropped)

        # 2. Group-split remaining train rows into train / val
        dom_train, dom_val = group_split_contexts(
            clean_train,
            val_ratio=val_ratio,
            seed=seed + idx * 17,
        )
        train_rows_by_domain[domain] = dom_train
        val_rows_by_domain[domain] = dom_val
        test_rows_by_domain[domain] = raw_test

    if not train_rows_by_domain:
        raise FileNotFoundError(f"No BIPIA domain files found under {bipia_path}")

    train_records = _build_split_records(
        rows_by_domain=train_rows_by_domain,
        attacks_by_category=train_attacks,
        split="train",
        max_attack_repetitions=max_attack_repetitions,
        seed=seed + 1,
    )
    val_records = _build_split_records(
        rows_by_domain=val_rows_by_domain,
        attacks_by_category=val_attacks,
        split="val",
        max_attack_repetitions=max_attack_repetitions,
        seed=seed + 2,
    )
    test_records = _build_split_records(
        rows_by_domain=test_rows_by_domain,
        attacks_by_category=test_attacks_raw,
        split="test",
        max_attack_repetitions=max_attack_repetitions,
        seed=seed + 3,
    )

    result = Bipia1AResult(
        train=train_records,
        val=val_records,
        test=test_records,
        train_attack_categories=sorted(train_attacks.keys()),
        val_attack_categories=sorted(val_attacks.keys()),
        test_attack_categories=sorted(test_attacks_raw.keys()),
    )

    audit = verify_bipia_1a_splits(
        result,
        max_attack_repetitions=max_attack_repetitions,
    )
    result.stats = {
        "domains_loaded": sorted(train_rows_by_domain.keys()),
        "leaked_train_rows_dropped": leaked_counts,
        "record_counts": {
            "train": len(train_records),
            "val": len(val_records),
            "test": len(test_records),
        },
        **audit,
    }
    return result
