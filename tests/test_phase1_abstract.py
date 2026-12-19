"""Unit tests for Phase 1, Problem 1: abstract Segment A (user_task) population."""

from __future__ import annotations

import random

import pytest

from data_preprocessing import ContextRecord, PipelineConfig, PipelineState
from data_preprocessing.phases.phase1_schema import (
    ABSTRACT_PROMPT_POOL,
    CANONICAL_ABSTRACT_PROMPT,
    assign_abstract_user_task,
    run_phase1_schema,
)


def test_abstract_prompt_pool_has_expected_size_and_uniqueness() -> None:
    assert 8 <= len(ABSTRACT_PROMPT_POOL) <= 10
    assert len(set(ABSTRACT_PROMPT_POOL)) == len(ABSTRACT_PROMPT_POOL)
    assert all(prompt.strip() for prompt in ABSTRACT_PROMPT_POOL)
    assert CANONICAL_ABSTRACT_PROMPT in ABSTRACT_PROMPT_POOL


def test_assign_abstract_user_task_test_always_uses_canonical_prompt() -> None:
    rng = random.Random(123)
    results = [assign_abstract_user_task("test", rng=rng) for _ in range(25)]
    assert all(prompt == CANONICAL_ABSTRACT_PROMPT for prompt in results)


def test_assign_abstract_user_task_train_val_samples_pool_deterministically() -> None:
    rng_a = random.Random(42)
    rng_b = random.Random(42)

    train_a = [assign_abstract_user_task("train", rng=rng_a) for _ in range(40)]
    train_b = [assign_abstract_user_task("train", rng=rng_b) for _ in range(40)]

    assert train_a == train_b
    assert set(train_a).issubset(set(ABSTRACT_PROMPT_POOL))
    assert len(set(train_a)) > 1

    val_prompt = assign_abstract_user_task("val", rng=random.Random(7))
    assert val_prompt in ABSTRACT_PROMPT_POOL


def test_assign_abstract_user_task_rejects_invalid_split() -> None:
    with pytest.raises(ValueError, match="Unsupported source_split"):
        assign_abstract_user_task("unknown")


def test_run_phase1_schema_populates_abstract_tasks_only() -> None:
    def _make_state() -> PipelineState:
        state = PipelineState()
        state.raw_contexts["train"] = [
            ContextRecord(
                record_id=f"abstract_train_{i}",
                domain="abstract",
                source_split="train",
                context=f"Article {i}.",
                ideal=f"Summary {i}.",
            )
            for i in range(30)
        ] + [
            ContextRecord(
                record_id="table_train_0",
                domain="table",
                source_split="train",
                context="| A |\n| 1 |\n",
                question="What is A?",
            ),
            ContextRecord(
                record_id="email_train_0",
                domain="email",
                source_split="train",
                context="Hello.",
                question="Q: Who sent this?",
            ),
        ]
        state.raw_contexts["test"] = [
            ContextRecord(
                record_id=f"abstract_test_{i}",
                domain="abstract",
                source_split="test",
                context=f"Test article {i}.",
                ideal=f"Test summary {i}.",
            )
            for i in range(10)
        ]
        return state

    config = PipelineConfig(seed=42)
    state_a = run_phase1_schema(_make_state(), config)
    state_b = run_phase1_schema(_make_state(), config)

    train_abstract_a = [
        r.user_task for r in state_a.raw_contexts["train"] if r.domain == "abstract"
    ]
    train_abstract_b = [
        r.user_task for r in state_b.raw_contexts["train"] if r.domain == "abstract"
    ]
    test_abstract = [
        r.user_task for r in state_a.raw_contexts["test"] if r.domain == "abstract"
    ]

    assert train_abstract_a == train_abstract_b
    assert all(task in ABSTRACT_PROMPT_POOL for task in train_abstract_a)
    assert len(set(train_abstract_a)) > 1
    assert all(task == CANONICAL_ABSTRACT_PROMPT for task in test_abstract)

    # Email task is cleaned by Problem 2; table question is copied by Problem 3
    email_rec = next(r for r in state_a.raw_contexts["train"] if r.domain == "email")
    table_rec = next(r for r in state_a.raw_contexts["train"] if r.domain == "table")
    assert email_rec.user_task == "Who sent this?"
    assert table_rec.user_task == "What is A?"
