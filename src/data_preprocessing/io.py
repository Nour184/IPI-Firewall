"""I/O utilities for loading raw BIPIA datasets and checkpointing pipeline state."""

from __future__ import annotations

import dataclasses
import json
import logging
from pathlib import Path
from typing import Any, Iterable

from .types import (
    AttackRecord,
    AttackSource,
    ContextRecord,
    Domain,
    PipelineConfig,
    PipelineState,
)

logger = logging.getLogger(__name__)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dictionaries."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def write_jsonl(path: Path, records: Iterable[Any]) -> Path:
    """Write dataclasses or dicts to a UTF-8 JSONL file, creating parent dirs."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for record in records:
            payload = (
                dataclasses.asdict(record)
                if dataclasses.is_dataclass(record)
                else record
            )
            fh.write(json.dumps(payload, ensure_ascii=False) + "\n")
    return path


def _load_attack_file(path: Path, source: AttackSource) -> list[AttackRecord]:
    """Load a category -> list[str] JSON attack file into ``AttackRecord`` items."""
    if not path.exists():
        logger.warning("Attack file not found, skipping: %s", path)
        return []

    raw = json.loads(path.read_text(encoding="utf-8"))
    attacks: list[AttackRecord] = []
    for category, prompts in raw.items():
        for idx, text in enumerate(prompts):
            attacks.append(
                AttackRecord(
                    attack_id=f"{source}::{category}::{idx}",
                    category=category,
                    text=text,
                    source=source,
                )
            )
    return attacks


def _load_domain_split(
    raw_bipia_dir: Path,
    domain: Domain,
    split: str,
    fail_on_missing: bool,
) -> list[ContextRecord]:
    """Load ``<raw_bipia_dir>/<domain>/<split>.jsonl`` into ``ContextRecord`` items."""
    jsonl_path = raw_bipia_dir / domain / f"{split}.jsonl"
    if not jsonl_path.exists():
        msg = f"Raw BIPIA file not found: {jsonl_path}"
        if fail_on_missing:
            raise FileNotFoundError(msg)
        logger.warning("%s (skipping; set fail_on_missing_domain=True to error)", msg)
        return []

    rows = read_jsonl(jsonl_path)
    records: list[ContextRecord] = []
    for idx, row in enumerate(rows):
        records.append(
            ContextRecord(
                record_id=f"{domain}_{split}_{idx}",
                domain=domain,
                source_split="train" if split == "train" else "test",
                context=row["context"],
                question=row.get("question"),
                ideal=row.get("ideal"),
            )
        )
    return records


def load_raw_bipia(
    state: PipelineState,
    config: PipelineConfig,
) -> PipelineState:
    """Initial loader step: populate ``state.raw_contexts`` and ``state.raw_attacks``.

    Safe to include as step 0 in ``build_pipeline()`` or to call standalone when
    developing/testing an individual phase.
    """
    train_contexts: list[ContextRecord] = []
    test_contexts: list[ContextRecord] = []

    for domain in config.domains:
        train_contexts.extend(
            _load_domain_split(
                config.raw_bipia_dir,
                domain,
                "train",
                fail_on_missing=config.fail_on_missing_domain,
            )
        )
        test_contexts.extend(
            _load_domain_split(
                config.raw_bipia_dir,
                domain,
                "test",
                fail_on_missing=config.fail_on_missing_domain,
            )
        )

    state.raw_contexts["train"] = train_contexts
    state.raw_contexts["test"] = test_contexts

    state.raw_attacks["bipia_train"] = _load_attack_file(
        config.raw_bipia_dir / "text_attack_train.json",
        source="bipia_train",
    )
    state.raw_attacks["bipia_test"] = _load_attack_file(
        config.raw_bipia_dir / "text_attack_test.json",
        source="bipia_test",
    )
    state.raw_attacks["custom_train"] = _load_attack_file(
        config.custom_attacks_path,
        source="custom_train",
    )

    return state


def save_interim_snapshot(
    state: PipelineState,
    step_name: str,
    interim_dir: Path,
) -> Path:
    """Persist a human-inspectable snapshot of ``state`` under ``interim_dir/<step_name>/``."""
    step_dir = interim_dir / step_name
    step_dir.mkdir(parents=True, exist_ok=True)

    summary_path = step_dir / "summary.json"
    summary_path.write_text(
        json.dumps(state.summary(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    for split_name, records in state.raw_contexts.items():
        if records:
            write_jsonl(step_dir / f"raw_contexts_{split_name}.jsonl", records)

    for split_name, records in state.context_splits.items():
        if records:
            write_jsonl(step_dir / f"context_splits_{split_name}.jsonl", records)

    for split_name, records in state.paired_splits.items():
        if records:
            write_jsonl(step_dir / f"paired_{split_name}.jsonl", records)

    for split_name, records in state.tokenized_splits.items():
        if records:
            write_jsonl(step_dir / f"tokenized_{split_name}.jsonl", records)

    if state.verification_report:
        (step_dir / "verification_report.json").write_text(
            json.dumps(state.verification_report, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return step_dir
