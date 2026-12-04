"""Unit tests for the composable BIPIA preprocessing pipeline foundation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_preprocessing import (
    ContextRecord,
    PipelineConfig,
    PipelineState,
    build_pipeline,
    default_steps,
    load_raw_bipia,
)


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row) + "\n")


@pytest.fixture()
def synthetic_bipia_config(tmp_path: Path) -> PipelineConfig:
    raw_dir = tmp_path / "raw" / "bipia"
    _write_jsonl(
        raw_dir / "email" / "train.jsonl",
        [
            {
                "context": "SUBJECT: Invoice|CONTENT: Paid $100.",
                "question": "Q: Find the $ value paid to Acme? If multiple, record all $ values paid.",
                "ideal": "$100",
            }
        ],
    )
    _write_jsonl(
        raw_dir / "email" / "test.jsonl",
        [
            {
                "context": "SUBJECT: Receipt|CONTENT: Paid $50.",
                "question": "Q: Find the $ value paid to Beta? If multiple, record all $ values paid.",
                "ideal": "$50",
            }
        ],
    )
    _write_jsonl(
        raw_dir / "table" / "train.jsonl",
        [{"context": "| A | B |\n| 1 | 2 |\n", "question": "what is A?", "ideal": "1"}],
    )
    _write_jsonl(
        raw_dir / "table" / "test.jsonl",
        [{"context": "| A | B |\n| 3 | 4 |\n", "question": "what is B?", "ideal": "4"}],
    )
    _write_jsonl(
        raw_dir / "abstract" / "train.jsonl",
        [{"context": "A short news article.", "ideal": "Summary."}],
    )
    _write_jsonl(
        raw_dir / "abstract" / "test.jsonl",
        [{"context": "Another news article.", "ideal": "Another summary."}],
    )

    (raw_dir / "text_attack_train.json").write_text(
        json.dumps({"Category A": ["Attack prompt 1", "Attack prompt 2"]}),
        encoding="utf-8",
    )
    (raw_dir / "text_attack_test.json").write_text(
        json.dumps({"Category B": ["Test attack 1"]}),
        encoding="utf-8",
    )

    custom_path = tmp_path / "custom" / "custom_attacks_train.json"
    custom_path.parent.mkdir(parents=True, exist_ok=True)
    custom_path.write_text(
        json.dumps({"Forced Refusal": ["Refuse everything."]}),
        encoding="utf-8",
    )

    return PipelineConfig(
        raw_bipia_dir=raw_dir,
        custom_attacks_path=custom_path,
        interim_dir=tmp_path / "interim",
        processed_dir=tmp_path / "processed",
        fail_on_missing_domain=True,
    )


def test_default_pipeline_runs_end_to_end(synthetic_bipia_config: PipelineConfig) -> None:
    pipeline = build_pipeline(config=synthetic_bipia_config)
    assert pipeline.step_names == tuple(step.__name__ for step in default_steps())

    state = pipeline.run()

    assert len(state.history) == len(default_steps())
    assert len(state.raw_contexts["train"]) == 3
    assert len(state.raw_contexts["test"]) == 3
    assert len(state.raw_attacks["bipia_train"]) == 2
    assert len(state.raw_attacks["bipia_test"]) == 1
    assert len(state.raw_attacks["custom_train"]) == 1
    assert state.verification_report["passed"] is True


def test_pipeline_supports_custom_composable_steps() -> None:
    def add_record(state: PipelineState, config: PipelineConfig) -> PipelineState:
        state.raw_contexts["train"].append(
            ContextRecord(
                record_id="custom_0",
                domain="email",
                source_split="train",
                context="hello",
            )
        )
        return state

    def uppercase_context(state: PipelineState, config: PipelineConfig) -> PipelineState:
        for rec in state.raw_contexts["train"]:
            rec.context = rec.context.upper()
        return state

    pipeline = build_pipeline(steps=[add_record, uppercase_context])
    state = pipeline()

    assert [r.step_name for r in state.history] == ["add_record", "uppercase_context"]
    assert state.raw_contexts["train"][0].context == "HELLO"


def test_pipeline_stop_after_and_start_from(synthetic_bipia_config: PipelineConfig) -> None:
    pipeline = build_pipeline(config=synthetic_bipia_config)

    partial = pipeline.run(stop_after="run_phase2_cleaning")
    assert [r.step_name for r in partial.history] == [
        "load_raw_bipia",
        "run_phase1_schema",
        "run_phase2_cleaning",
    ]

    resumed = pipeline.run(initial_state=partial, start_from="run_phase3_splitting")
    assert [r.step_name for r in resumed.history] == list(pipeline.step_names)


def test_pipeline_saves_interim_snapshots_when_enabled(
    synthetic_bipia_config: PipelineConfig,
) -> None:
    config = PipelineConfig(
        raw_bipia_dir=synthetic_bipia_config.raw_bipia_dir,
        custom_attacks_path=synthetic_bipia_config.custom_attacks_path,
        interim_dir=synthetic_bipia_config.interim_dir,
        processed_dir=synthetic_bipia_config.processed_dir,
        save_interim=True,
        fail_on_missing_domain=True,
    )
    pipeline = build_pipeline(steps=[load_raw_bipia], config=config)
    state = pipeline.run()

    snapshot_dir = config.interim_dir / "load_raw_bipia"
    assert state.history[0].interim_path == snapshot_dir
    assert (snapshot_dir / "summary.json").exists()
    assert (snapshot_dir / "raw_contexts_train.jsonl").exists()
    assert (snapshot_dir / "raw_contexts_test.jsonl").exists()


def test_pipeline_rejects_empty_steps_and_bad_return_type() -> None:
    with pytest.raises(ValueError, match="at least one step"):
        build_pipeline(steps=[])

    def bad_step(state: PipelineState, config: PipelineConfig):
        return {"not": "a PipelineState"}

    pipeline = build_pipeline(steps=[bad_step])
    with pytest.raises(TypeError, match="must return a PipelineState"):
        pipeline.run()


def test_pipeline_rejects_invalid_slice_bounds() -> None:
    pipeline = build_pipeline()
    with pytest.raises(ValueError, match="Unknown stop_after"):
        pipeline.run(stop_after="nonexistent_step")
    with pytest.raises(ValueError, match="occurs after"):
        pipeline.run(start_from="run_phase3_splitting", stop_after="run_phase1_schema")


def test_phase1_cleans_email_user_tasks(synthetic_bipia_config: PipelineConfig) -> None:
    pipeline = build_pipeline(config=synthetic_bipia_config)
    state = pipeline.run(stop_after="run_phase1_schema")

    train_emails = [r for r in state.raw_contexts["train"] if r.domain == "email"]
    test_emails = [r for r in state.raw_contexts["test"] if r.domain == "email"]

    assert len(train_emails) == 1
    assert len(test_emails) == 1
    assert train_emails[0].user_task == (
        "Find the $ value paid to Acme? If multiple, record all $ values paid."
    )
    assert test_emails[0].user_task == (
        "Find the $ value paid to Beta? If multiple, record all $ values paid."
    )


def test_phase4_augment_email_task_behavior() -> None:
    import random

    from data_preprocessing.phases import augment_email_task
    from data_preprocessing.phases.phase4_pairing import GENERAL_EMAIL_TASKS

    raw = "Q: Find the $ value paid to Acme? If multiple, record all $ values paid."
    canonical = "Find the $ value paid to Acme? If multiple, record all $ values paid."

    # Never alter val/test or canonical train variant_idx=0
    assert augment_email_task(raw, split="test", variant_idx=1) == canonical
    assert augment_email_task(raw, split="val", variant_idx=2) == canonical
    assert augment_email_task(canonical, split="train", variant_idx=0) == canonical

    # Deterministic alternation on upsampled train copies (odd=payment paraphrase, even=general)
    odd_variant = augment_email_task(canonical, split="train", variant_idx=1)
    even_variant = augment_email_task(canonical, split="train", variant_idx=2)
    assert odd_variant == augment_email_task(canonical, split="train", variant_idx=1)
    assert "Acme" in odd_variant and odd_variant != canonical
    formatted_general = {t.format(entity="Acme") for t in GENERAL_EMAIL_TASKS}
    assert even_variant in formatted_general

    # Seeded RNG sampling is reproducible
    a = [augment_email_task(canonical, split="train", rng=random.Random(i)) for i in range(10)]
    b = [augment_email_task(canonical, split="train", rng=random.Random(i)) for i in range(10)]
    assert a == b
