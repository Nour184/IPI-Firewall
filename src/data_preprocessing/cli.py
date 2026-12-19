"""CLI to build and export Phase 4 paired JSONL splits to a chosen directory.

Runs ``load_raw_bipia`` -> Phase 1 -> Phase 2 -> Phase 3 -> Phase 4 and writes
``train.jsonl``, ``val.jsonl``, ``test.jsonl``, ``test.sha256``, and
``phase4_manifest.json`` into ``--output-dir`` via ``export_paired_splits``.

Usage::

    python -m data_preprocessing.cli --output-dir dataset/processed
    python -m data_preprocessing.cli --output-dir /content/drive/MyDrive/IPI-Firewall/dataset/processed
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from .phases.phase4_pairing import export_paired_splits
from .pipeline import build_pipeline
from .types import PipelineConfig


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate Phase 4 train/val/test JSONL splits in a target directory."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PipelineConfig().processed_dir,
        help="Directory to write train.jsonl, val.jsonl, test.jsonl, test.sha256, and manifest.",
    )
    parser.add_argument(
        "--raw-bipia-dir",
        type=Path,
        default=PipelineConfig().raw_bipia_dir,
        help="Path to raw BIPIA directory.",
    )
    parser.add_argument(
        "--custom-attacks-path",
        type=Path,
        default=PipelineConfig().custom_attacks_path,
        help="Path to custom_attacks_train.json.",
    )
    parser.add_argument("--seed", type=int, default=PipelineConfig().seed)
    parser.add_argument("--val-ratio", type=float, default=PipelineConfig().val_ratio)
    parser.add_argument(
        "--save-interim",
        action="store_true",
        help="Save per-phase interim snapshots under dataset/interim.",
    )
    parser.add_argument(
        "--fail-on-missing-domain",
        action="store_true",
        help="Error if any raw domain JSONL file is missing.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Path]:
    args = parse_args(argv)
    config = PipelineConfig(
        raw_bipia_dir=args.raw_bipia_dir,
        custom_attacks_path=args.custom_attacks_path,
        processed_dir=args.output_dir,
        seed=args.seed,
        val_ratio=args.val_ratio,
        save_interim=args.save_interim,
        fail_on_missing_domain=args.fail_on_missing_domain,
    )

    pipeline = build_pipeline(config=config)
    state = pipeline.run(stop_after="run_phase4_pairing")
    written = export_paired_splits(state, output_dir=args.output_dir)

    summary = state.artifacts.get("phase4_summary", {})
    for split_name in ("train", "val", "test"):
        if split_name in written:
            total = summary.get(split_name, {}).get("total", len(state.paired_splits[split_name]))
            print(f"Wrote {split_name}.jsonl ({total} rows) -> {written[split_name]}")
    if "manifest" in written:
        print(f"Wrote manifest -> {written['manifest']}")
    return written


if __name__ == "__main__":
    main()
