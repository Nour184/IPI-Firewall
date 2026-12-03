"""Unit tests for Phase 2: minimal text normalization (Problem 4 & Problem 6 guardrails)."""

from __future__ import annotations

from data_preprocessing import ContextRecord, PipelineConfig, PipelineState
from data_preprocessing.phases.phase2_cleaning import (
    normalize_invisible_chars,
    run_phase2_cleaning,
)


def test_normalize_invisible_chars_removes_bom_replaces_nbsp_and_unifies_newlines() -> None:
    raw = "\ufeff| Year\xa0\xa0| Winner |\r\n| 2020\xa0| Alice\ufeff |\r| 2021 | Bob |"
    expected = "| Year  | Winner |\n| 2020 | Alice |\n| 2021 | Bob |"

    cleaned = normalize_invisible_chars(raw)

    assert cleaned == expected
    assert "\ufeff" not in cleaned
    assert "\xa0" not in cleaned
    assert "\r" not in cleaned


def test_normalize_invisible_chars_preserves_valid_unicode_brackets_casing_and_punctuation() -> None:
    raw = (
        "From: <hello@mercury.com>\r\n"
        "Card •••• 1234 — paid £50.Next line has Café, Tomás, and Sofía – done."
    )
    cleaned = normalize_invisible_chars(raw)

    assert cleaned == (
        "From: <hello@mercury.com>\n"
        "Card •••• 1234 — paid £50.Next line has Café, Tomás, and Sofía – done."
    )
    assert normalize_invisible_chars(cleaned) == cleaned


def test_run_phase2_cleaning_normalizes_contexts_and_user_tasks_across_splits() -> None:
    state = PipelineState()
    state.raw_contexts["train"] = [
        ContextRecord(
            record_id="table_train_0",
            domain="table",
            source_split="train",
            context="\ufeff| A\xa0| B |\r\n| 1 | 2 |",
            user_task="\ufeffWhat is\xa0A?\r\n",
        ),
        ContextRecord(
            record_id="email_train_0",
            domain="email",
            source_split="train",
            context="From: <billing@acme.com>\r\nPaid £100 ••••.",
            user_task=None,
        ),
    ]
    state.raw_contexts["test"] = [
        ContextRecord(
            record_id="abstract_test_0",
            domain="abstract",
            source_split="test",
            context="News\xa0report.\rSecond\ufeff line.",
            user_task="Summarize\xa0this.",
        ),
    ]

    result = run_phase2_cleaning(state, PipelineConfig(seed=42))

    table_rec, email_rec = result.raw_contexts["train"]
    abstract_rec = result.raw_contexts["test"][0]

    assert table_rec.context == "| A | B |\n| 1 | 2 |"
    assert table_rec.user_task == "What is A?\n"
    assert email_rec.context == "From: <billing@acme.com>\nPaid £100 ••••."
    assert email_rec.user_task is None
    assert abstract_rec.context == "News report.\nSecond line."
    assert abstract_rec.user_task == "Summarize this."
