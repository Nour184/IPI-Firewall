"""Unit tests for Phase 3: leakage removal & splitting (Problem 7)."""

from __future__ import annotations

import pytest

from data_preprocessing import ContextRecord, PipelineConfig, PipelineState, build_pipeline
from data_preprocessing.phases.phase3_splitting import (
    compute_context_group_id,
    normalize_context_key,
    remove_train_test_leakage,
    run_phase3_splitting,
)


def test_context_group_id_is_deterministic_and_ws_case_invariant() -> None:
    a = "  SUBJECT: Invoice\n\nPaid   $100 to Acme. "
    b = "subject: invoice paid $100 to acme."

    assert normalize_context_key(a) == normalize_context_key(b)
    assert compute_context_group_id(a) == compute_context_group_id(b)
    assert compute_context_group_id(a) != compute_context_group_id("different context")


def test_remove_train_test_leakage_drops_leaked_train_and_keeps_test_intact() -> None:
    train = [
        ContextRecord(
            record_id="email_train_0",
            domain="email",
            source_split="train",
            context="SUBJECT: Mercury|CONTENT: Paid $100.",
        ),
        ContextRecord(
            record_id="email_train_1",
            domain="email",
            source_split="train",
            context="  subject: mercury|content:   paid $100. ",
        ),
        ContextRecord(
            record_id="email_train_2",
            domain="email",
            source_split="train",
            context="SUBJECT: Unique|CONTENT: Paid $250.",
        ),
    ]
    test = [
        ContextRecord(
            record_id="email_test_0",
            domain="email",
            source_split="test",
            context="SUBJECT: Mercury|CONTENT: Paid $100.",
        ),
    ]

    clean_train, removed = remove_train_test_leakage(train, test)

    assert [r.record_id for r in clean_train] == ["email_train_2"]
    assert [r.record_id for r in removed] == ["email_train_0", "email_train_1"]
    assert len(test) == 1


def test_run_phase3_splitting_populates_splits_group_ids_and_audit_artifact() -> None:
    state = PipelineState()
    state.raw_contexts["train"] = [
        ContextRecord(
            record_id="email_train_0",
            domain="email",
            source_split="train",
            context="Shared email body.",
        ),
        ContextRecord(
            record_id="email_train_1",
            domain="email",
            source_split="train",
            context="Clean email body.",
        ),
        ContextRecord(
            record_id="table_train_0",
            domain="table",
            source_split="train",
            context="| A | B |\n| 1 | 2 |",
        ),
    ]
    state.raw_contexts["test"] = [
        ContextRecord(
            record_id="email_test_0",
            domain="email",
            source_split="test",
            context="Shared email body.",
        ),
    ]

    result = run_phase3_splitting(state, PipelineConfig(seed=42))

    # Original raw_contexts preserved for downstream Phase 6 audit
    assert len(result.raw_contexts["train"]) == 3
    assert len(result.raw_contexts["test"]) == 1

    # Leaked row removed from train; test untouched
    assert [r.record_id for r in result.context_splits["train"]] == [
        "email_train_1",
        "table_train_0",
    ]
    assert [r.record_id for r in result.context_splits["test"]] == ["email_test_0"]
    assert result.artifacts["phase3_leakage_removed"] == ["email_train_0"]

    # Deterministic context_group_id populated everywhere and disjoint between train/test
    train_ids = {r.context_group_id for r in result.context_splits["train"]}
    test_ids = {r.context_group_id for r in result.context_splits["test"]}
    assert None not in train_ids
    assert None not in test_ids
    assert train_ids.isdisjoint(test_ids)


def test_real_bipia_email_leakage_removes_exact_11_rows() -> None:
    config = PipelineConfig()
    if not (config.raw_bipia_dir / "email" / "train.jsonl").exists():
        pytest.skip("Raw BIPIA dataset not present locally")

    pipeline = build_pipeline(config=config)
    state = pipeline.run(stop_after="run_phase3_splitting")

    train_emails = [r for r in state.context_splits["train"] if r.domain == "email"]
    test_emails = [r for r in state.context_splits["test"] if r.domain == "email"]
    removed = state.artifacts["phase3_leakage_removed"]

    assert len(removed) == 11
    assert len(train_emails) == 39
    assert len({r.context_group_id for r in train_emails}) == 34
    assert len(test_emails) == 50

    train_ids = {r.context_group_id for r in state.context_splits["train"]}
    test_ids = {r.context_group_id for r in state.context_splits["test"]}
    assert train_ids.isdisjoint(test_ids)
