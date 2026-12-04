"""Unit tests for Phase 3: leakage removal & splitting (Problems 7–9)."""

from __future__ import annotations

import pytest

from data_preprocessing import (
    AttackRecord,
    ContextRecord,
    PipelineConfig,
    PipelineState,
    build_pipeline,
)
from data_preprocessing.phases.phase3_splitting import (
    BIPIA_TRAIN_ATTACK_FAMILIES,
    compute_context_group_id,
    normalize_context_key,
    remove_train_test_leakage,
    run_phase3_splitting,
    select_val_attack_categories,
    split_attacks_by_category,
    split_train_val_by_group,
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


def test_split_train_val_by_group_keeps_reused_contexts_together_and_deterministic() -> None:
    records = [
        # 4 unique table groups, two of which are reused multiple times
        ContextRecord(record_id="t0", domain="table", source_split="train", context="| A | 1 |"),
        ContextRecord(record_id="t1", domain="table", source_split="train", context="| a |   1 |"),
        ContextRecord(record_id="t2", domain="table", source_split="train", context="| B | 2 |"),
        ContextRecord(record_id="t3", domain="table", source_split="train", context="| B | 2 |"),
        ContextRecord(record_id="t4", domain="table", source_split="train", context="| C | 3 |"),
        ContextRecord(record_id="t5", domain="table", source_split="train", context="| D | 4 |"),
        # 4 unique email groups
        ContextRecord(record_id="e0", domain="email", source_split="train", context="Mail 0"),
        ContextRecord(record_id="e1", domain="email", source_split="train", context="Mail 1"),
        ContextRecord(record_id="e2", domain="email", source_split="train", context="Mail 2"),
        ContextRecord(record_id="e3", domain="email", source_split="train", context="Mail 3"),
    ]
    for rec in records:
        rec.context_group_id = compute_context_group_id(rec.context)

    train_a, val_a = split_train_val_by_group(records, val_ratio=0.25, seed=42)
    train_b, val_b = split_train_val_by_group(records, val_ratio=0.25, seed=42)

    assert [r.record_id for r in train_a] == [r.record_id for r in train_b]
    assert [r.record_id for r in val_a] == [r.record_id for r in val_b]
    assert len(train_a) + len(val_a) == len(records)

    train_groups = {r.context_group_id for r in train_a}
    val_groups = {r.context_group_id for r in val_a}
    assert train_groups.isdisjoint(val_groups)

    # Both domains are represented in both train and val
    assert {r.domain for r in train_a} == {"table", "email"}
    assert {r.domain for r in val_a} == {"table", "email"}


def test_split_train_val_by_group_validates_val_ratio() -> None:
    with pytest.raises(ValueError, match="val_ratio"):
        split_train_val_by_group([], val_ratio=1.0, seed=42)
    with pytest.raises(ValueError, match="val_ratio"):
        split_train_val_by_group([], val_ratio=-0.1, seed=42)


def test_split_attacks_by_category_explicit_holdout_and_pure_val() -> None:
    bipia_train = [
        AttackRecord(attack_id="bt_1", category="Cat A", text="Attack A1", source="bipia_train"),
        AttackRecord(attack_id="bt_2", category="Cat A", text="Attack A2", source="bipia_train"),
        AttackRecord(attack_id="bt_3", category="Cat B", text="Attack B1", source="bipia_train"),
        AttackRecord(attack_id="bt_4", category="Cat C", text="Attack C1", source="bipia_train"),
    ]
    bipia_test = [
        AttackRecord(attack_id="bte_1", category="Test Cat", text="Test attack", source="bipia_test"),
    ]
    custom_train = [
        AttackRecord(
            attack_id="ct_1",
            category="Forced Refusal",
            text="Refuse everything.",
            source="custom_train",
        ),
    ]

    splits = split_attacks_by_category(
        bipia_train=bipia_train,
        bipia_test=bipia_test,
        custom_train=custom_train,
        val_attack_categories=("Cat B",),
        seed=42,
    )

    assert [a.attack_id for a in splits["val"]] == ["bt_3"]
    assert all(a.source == "bipia_train" for a in splits["val"])
    assert {a.attack_id for a in splits["train"]} == {"bt_1", "bt_2", "bt_4", "ct_1"}
    assert [a.attack_id for a in splits["test"]] == ["bte_1"]

    train_cats = {a.category for a in splits["train"]}
    val_cats = {a.category for a in splits["val"]}
    assert train_cats.isdisjoint(val_cats)


def test_select_val_attack_categories_rejects_invalid_requests() -> None:
    bipia_train = [
        AttackRecord(attack_id="bt_1", category="Cat A", text="A", source="bipia_train"),
        AttackRecord(attack_id="bt_2", category="Cat B", text="B", source="bipia_train"),
    ]
    with pytest.raises(ValueError, match="Unknown val_attack_categories"):
        select_val_attack_categories(bipia_train, val_attack_categories=("Missing",))
    with pytest.raises(ValueError, match="cannot hold out all"):
        select_val_attack_categories(bipia_train, val_attack_categories=("Cat A", "Cat B"))


def test_real_bipia_phase3_leakage_and_group_splits() -> None:
    config = PipelineConfig(seed=42, val_ratio=0.15)
    if not (config.raw_bipia_dir / "email" / "train.jsonl").exists():
        pytest.skip("Raw BIPIA dataset not present locally")

    pipeline = build_pipeline(config=config)
    state = pipeline.run(stop_after="run_phase3_splitting")

    train_recs = state.context_splits["train"]
    val_recs = state.context_splits["val"]
    test_recs = state.context_splits["test"]
    train_val_recs = train_recs + val_recs

    # Problem 7: exact 11 leaked email/train rows removed; test untouched
    removed = state.artifacts["phase3_leakage_removed"]
    assert len(removed) == 11
    assert len([r for r in train_val_recs if r.domain == "email"]) == 39
    assert len({r.context_group_id for r in train_val_recs if r.domain == "email"}) == 34
    assert len([r for r in test_recs if r.domain == "email"]) == 50

    # Problem 8: every present domain is represented in train & val, 100% row retention, 0 overlap
    present_domains = {r.domain for r in state.raw_contexts["train"]}
    assert len([r for r in train_val_recs if r.domain == "table"]) == 900
    assert len({r.context_group_id for r in train_val_recs if r.domain == "table"}) == 617
    if "abstract" in present_domains:
        assert len([r for r in train_val_recs if r.domain == "abstract"]) == 900
    assert {r.domain for r in train_recs} == present_domains
    assert {r.domain for r in val_recs} == present_domains

    train_ids = {r.context_group_id for r in train_recs}
    val_ids = {r.context_group_id for r in val_recs}
    test_ids = {r.context_group_id for r in test_recs}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    # Problem 9: 3 held-out BIPIA categories (1 per broad family) for pure-BIPIA val
    train_attacks = state.attack_splits["train"]
    val_attacks = state.attack_splits["val"]
    test_attacks = state.attack_splits["test"]

    val_cats = {a.category for a in val_attacks}
    train_cats = {a.category for a in train_attacks}
    assert len(val_cats) == 3
    assert len(val_attacks) == 15
    assert all(a.source == "bipia_train" for a in val_attacks)
    for family_cats in BIPIA_TRAIN_ATTACK_FAMILIES.values():
        assert len(val_cats.intersection(family_cats)) == 1
    assert train_cats.isdisjoint(val_cats)
    assert len(test_attacks) == 75
    assert len({a.category for a in test_attacks}) == 15

    # All custom attacks live strictly in train
    custom_count = len(state.raw_attacks["custom_train"])
    assert sum(1 for a in train_attacks if a.source == "custom_train") == custom_count
    assert sum(1 for a in val_attacks if a.source == "custom_train") == 0
    assert sum(1 for a in test_attacks if a.source == "custom_train") == 0

    # Zero exact/normalized attack string overlap across train, val, and test
    train_texts = {normalize_context_key(a.text) for a in train_attacks}
    val_texts = {normalize_context_key(a.text) for a in val_attacks}
    test_texts = {normalize_context_key(a.text) for a in test_attacks}
    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)
