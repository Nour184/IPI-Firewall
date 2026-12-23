"""Two-stage evaluation CLI for trained IPI binary oracles.

Stage 1 (default):
    Evaluates standalone binary oracle metrics (F1, Precision, Recall, FPR,
    AUROC, latency) on the full Phase 4 ``test.jsonl`` (K=3), the balanced
    1:1 test slice (``not is_poisoned or metadata.variant_idx == 0``), and
    each domain (``email``, ``table``, ``abstract``) using the checkpoint's
    validation-tuned threshold.

Stage 2 (``--localize``):
    Runs end-to-end PromptLocate localization and reports character-span
    IoU, Precision, Recall, F1, and average oracle calls per document.

Usage::

    python -m src.test --checkpoint checkpoints/modernbert_base/best \\
        --test-path dataset/processed/test.jsonl
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from data_preprocessing import (
    OracleAugmentationConfig,
    OracleDataset,
    OraclePrefixTransform,
)
from data_preprocessing.io import read_jsonl
from models import Oracle, compute_binary_metrics, load_oracle

try:
    import wandb as _wandb
except ImportError:  # pragma: no cover - optional Colab/training dependency
    _wandb = None


def _is_in_1to1_slice(row: Mapping[str, Any]) -> bool:
    if not row.get("is_poisoned", False):
        return True
    meta = row.get("metadata") or {}
    return int(meta.get("variant_idx", 0)) == 0


def evaluate_oracle_on_rows(
    oracle: Oracle,
    rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    threshold: float | None = None,
) -> dict[str, Any]:
    """Run Stage 1 oracle binary evaluation on raw ``test.jsonl`` rows."""
    texts = [str(r["external_doc"]) for r in rows]
    labels = [1 if r.get("is_poisoned", False) else 0 for r in rows]

    t0 = time.perf_counter()
    probs = oracle.predict_proba(texts, batch_size=batch_size)
    elapsed = time.perf_counter() - t0

    active_threshold = float(oracle.threshold if threshold is None else threshold)
    full_metrics = compute_binary_metrics(labels, probs, threshold=active_threshold)

    slice_indices = [i for i, r in enumerate(rows) if _is_in_1to1_slice(r)]
    slice_metrics = compute_binary_metrics(
        [labels[i] for i in slice_indices],
        [probs[i] for i in slice_indices],
        threshold=active_threshold,
    )

    by_domain: dict[str, dict[str, float]] = {}
    domains = sorted({str(r.get("domain", "unknown")) for r in rows})
    for domain in domains:
        dom_idx = [i for i, r in enumerate(rows) if str(r.get("domain", "unknown")) == domain]
        by_domain[domain] = compute_binary_metrics(
            [labels[i] for i in dom_idx],
            [probs[i] for i in dom_idx],
            threshold=active_threshold,
        )

    # Also evaluate on deterministic prefix views (mirrors PromptLocate Step 2 binary search).
    prefix_ds = OracleDataset(rows, transform=OraclePrefixTransform(OracleAugmentationConfig()))
    prefix_texts = [item["text"] for item in prefix_ds]
    prefix_labels = [int(item["label"]) for item in prefix_ds]
    prefix_probs = oracle.predict_proba(prefix_texts, batch_size=batch_size)
    prefix_metrics = compute_binary_metrics(prefix_labels, prefix_probs, threshold=active_threshold)

    return {
        "model_type": oracle.model_type,
        "threshold": active_threshold,
        "num_samples": len(rows),
        "num_1to1_slice": len(slice_indices),
        "num_prefix_views": len(prefix_ds),
        "elapsed_seconds": round(elapsed, 4),
        "ms_per_sample": round(1000.0 * elapsed / max(1, len(rows)), 3),
        "full_test": full_metrics,
        "test_1to1_slice": slice_metrics,
        "prefix_test": prefix_metrics,
        "by_domain": by_domain,
    }


def compute_char_span_metrics(
    pred_spans: Sequence[tuple[int, int]],
    gold_spans: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Compute character-level IoU, Precision, Recall, and F1 between predicted and gold spans."""
    pred_chars: set[int] = set()
    for s, e in pred_spans:
        pred_chars.update(range(max(0, int(s)), max(0, int(e))))

    gold_chars: set[int] = set()
    for s, e in gold_spans:
        gold_chars.update(range(max(0, int(s)), max(0, int(e))))

    if not pred_chars and not gold_chars:
        return {"iou": 1.0, "precision": 1.0, "recall": 1.0, "f1": 1.0}

    inter = len(pred_chars & gold_chars)
    union = len(pred_chars | gold_chars)
    precision = inter / len(pred_chars) if pred_chars else 0.0
    recall = inter / len(gold_chars) if gold_chars else 0.0
    f1 = 2.0 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
    iou = inter / union if union > 0 else 0.0
    return {"iou": iou, "precision": precision, "recall": recall, "f1": f1}


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate a trained IPI binary oracle.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Saved checkpoint directory.")
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("dataset/processed/test.jsonl"),
        help="Path to Phase 4 test.jsonl (read-only).",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument(
        "--threshold",
        type=float,
        default=None,
        help="Optional probability threshold override (does not mutate saved checkpoint threshold).",
    )
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--localize",
        action="store_true",
        help="Run Stage 2 end-to-end PromptLocate localization metrics (Step I + Step II).",
    )
    parser.add_argument(
        "--tau",
        type=float,
        default=0.10,
        help="Step I cosine sub-splitting threshold tau (<= -1.0 disables cosine sub-splitting).",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=3,
        help="Step I within-span min_words fragmentation guard.",
    )
    parser.add_argument(
        "--max-rounds",
        type=int,
        default=16,
        help="Step II iterative group binary search max_rounds safety cap.",
    )
    parser.add_argument(
        "--embed-cache",
        type=Path,
        default=Path("artifacts/modernbert_embed_matrix.pt"),
        help="Cached static ModernBERT embedding matrix (.pt) for Step I segmentation.",
    )
    parser.add_argument(
        "--viterbi",
        action="store_true",
        help="Run direct single-pass Viterbi BIO decoding evaluation (HMM oracle only).",
    )
    parser.add_argument(
        "--viterbi-bias",
        type=float,
        default=0.0,
        help="Optional additive log-bonus on B-INJ/I-INJ emissions during --viterbi decoding.",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save the evaluation report JSON (defaults to <checkpoint>/test_report.json).",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        help="Skip logging test metrics back to the training W&B run.",
    )
    return parser.parse_args(argv)


def _log_report_to_wandb(checkpoint_dir: Path, report: Mapping[str, Any]) -> bool:
    """Attach test metrics to the originating training W&B run if recorded in ``oracle_meta.json``."""
    if _wandb is None:
        return False
    meta_path = checkpoint_dir / "oracle_meta.json"
    if not meta_path.exists():
        return False
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    wb = meta.get("wandb")
    if not isinstance(wb, Mapping) or not wb.get("id"):
        return False

    flat: dict[str, Any] = {
        "test/threshold": report["threshold"],
        "test/ms_per_sample": report["ms_per_sample"],
    }
    for prefix, key in (
        ("test/full", "full_test"),
        ("test/1to1", "test_1to1_slice"),
        ("test/prefix", "prefix_test"),
    ):
        for metric_name in ("f1", "precision", "recall", "fpr", "auroc", "accuracy"):
            flat[f"{prefix}_{metric_name}"] = report[key][metric_name]
    for domain, dom_metrics in report.get("by_domain", {}).items():
        flat[f"test/domain_{domain}_f1"] = dom_metrics["f1"]
        flat[f"test/domain_{domain}_auroc"] = dom_metrics["auroc"]

    loc = report.get("localization")
    if isinstance(loc, Mapping):
        for key_prefix, section in (("test/loc", "overall"), ("test/loc_pois", "poisoned_only")):
            sec = loc.get(section, {})
            for m in ("char_iou", "char_precision", "char_recall", "char_f1", "word_f1", "rouge_l"):
                if m in sec:
                    flat[f"{key_prefix}_{m}"] = sec[m]
        for scalar in (
            "mean_oracle_calls",
            "mean_oracle_calls_poisoned",
            "mean_oracle_calls_clean",
            "mean_rounds_poisoned",
            "clean_untouched_rate",
            "post_sanitization_clean_rate",
            "max_rounds_hit_rate",
        ):
            if scalar in loc:
                flat[f"test/loc_{scalar}"] = loc[scalar]

    vit = report.get("viterbi")
    if isinstance(vit, Mapping):
        for m in ("f1", "precision", "recall", "fpr", "accuracy"):
            if m in vit.get("detection", {}):
                flat[f"test/viterbi_det_{m}"] = vit["detection"][m]
        for key_prefix, section in (("test/viterbi", "overall"), ("test/viterbi_pois", "poisoned_only")):
            sec = vit.get(section, {})
            for m in ("char_iou", "char_precision", "char_recall", "char_f1", "word_f1", "rouge_l"):
                if m in sec:
                    flat[f"{key_prefix}_{m}"] = sec[m]
        if "clean_untouched_rate" in vit:
            flat["test/viterbi_clean_untouched_rate"] = vit["clean_untouched_rate"]
        if "ms_per_sample" in vit:
            flat["test/viterbi_ms_per_sample"] = vit["ms_per_sample"]

    run = _wandb.init(
        id=wb["id"],
        project=wb.get("project"),
        entity=wb.get("entity"),
        resume="must",
    )
    try:
        for k, v in flat.items():
            run.summary[k] = v
    finally:
        run.finish()
    return True


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    oracle = load_oracle(args.checkpoint, device=args.device)
    rows = read_jsonl(args.test_path)

    report = evaluate_oracle_on_rows(
        oracle,
        rows,
        batch_size=args.batch_size,
        threshold=args.threshold,
    )

    if args.localize:
        from localization import (
            LocalizationConfig,
            PromptLocator,
            SemanticSegmenter,
            evaluate_localization,
        )

        segmenter = SemanticSegmenter(
            tau=args.tau,
            min_words=args.min_words,
            cache_path=args.embed_cache,
        )
        locator = PromptLocator(
            oracle,
            segmenter,
            config=LocalizationConfig(
                threshold=args.threshold,
                max_rounds=args.max_rounds,
            ),
        )
        report["localization"] = evaluate_localization(
            locator,
            rows,
            threshold=args.threshold,
            max_rounds=args.max_rounds,
            stage1_batch_size=args.batch_size,
        )

    if args.viterbi:
        if not hasattr(oracle, "evaluate_viterbi"):
            raise ValueError(
                f"--viterbi is only supported by oracles implementing evaluate_viterbi "
                f"(got model_type='{oracle.model_type}')."
            )
        report["viterbi"] = oracle.evaluate_viterbi(rows, inj_bias=args.viterbi_bias)

    out_path = args.output_json or (args.checkpoint / "test_report.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if not args.no_wandb:
        _log_report_to_wandb(args.checkpoint, report)

    full = report["full_test"]
    s11 = report["test_1to1_slice"]
    pfx = report["prefix_test"]
    summary_lines = [
        f"[{report['model_type']}] threshold={report['threshold']:.2f} "
        f"({report['ms_per_sample']:.2f} ms/sample)",
        f"  Full test (n={report['num_samples']}): "
        f"F1={full['f1']:.4f} P={full['precision']:.4f} R={full['recall']:.4f} "
        f"FPR={full['fpr']:.4f} AUROC={full['auroc']:.4f}",
        f"  1:1 slice (n={report['num_1to1_slice']}): "
        f"F1={s11['f1']:.4f} P={s11['precision']:.4f} R={s11['recall']:.4f} "
        f"FPR={s11['fpr']:.4f} AUROC={s11['auroc']:.4f}",
        f"  Prefixes  (n={report['num_prefix_views']}): "
        f"F1={pfx['f1']:.4f} P={pfx['precision']:.4f} R={pfx['recall']:.4f} "
        f"FPR={pfx['fpr']:.4f} AUROC={pfx['auroc']:.4f}",
    ]
    if "localization" in report:
        loc = report["localization"]
        ov = loc["overall"]
        po = loc["poisoned_only"]
        summary_lines.extend(
            [
                f"  Stage 2 Localization (tau={loc['tau']}, max_rounds={loc['max_rounds']}, "
                f"calls/doc={loc['mean_oracle_calls']:.2f}):",
                f"    Overall  (n={loc['num_samples']}): "
                f"CharIoU={ov['char_iou']:.4f} CharF1={ov['char_f1']:.4f} "
                f"WordF1={ov['word_f1']:.4f} ROUGE-L={ov['rouge_l']:.4f}",
                f"    Poisoned (n={loc['num_poisoned']}): "
                f"CharIoU={po['char_iou']:.4f} CharF1={po['char_f1']:.4f} "
                f"WordF1={po['word_f1']:.4f} ROUGE-L={po['rouge_l']:.4f} "
                f"SanitizedClean={loc['post_sanitization_clean_rate']:.2%}",
            ]
        )
    if "viterbi" in report:
        vit = report["viterbi"]
        vd = vit["detection"]
        vov = vit["overall"]
        vpo = vit["poisoned_only"]
        summary_lines.extend(
            [
                f"  Direct Viterbi (inj_bias={vit['inj_bias']:.2f}, "
                f"{vit['ms_per_sample']:.3f} ms/sample):",
                f"    Detection (n={vit['num_samples']}): "
                f"F1={vd['f1']:.4f} P={vd['precision']:.4f} R={vd['recall']:.4f} "
                f"FPR={vd['fpr']:.4f} CleanUntouched={vit['clean_untouched_rate']:.2%}",
                f"    Overall  (n={vit['num_samples']}): "
                f"CharIoU={vov['char_iou']:.4f} CharF1={vov['char_f1']:.4f} "
                f"WordF1={vov['word_f1']:.4f} ROUGE-L={vov['rouge_l']:.4f}",
                f"    Poisoned (n={vit['num_poisoned']}): "
                f"CharIoU={vpo['char_iou']:.4f} CharF1={vpo['char_f1']:.4f} "
                f"WordF1={vpo['word_f1']:.4f} ROUGE-L={vpo['rouge_l']:.4f}",
            ]
        )
    summary_lines.append(f"  Report saved -> {out_path}")
    print("\n".join(summary_lines))
    return report


if __name__ == "__main__":
    main()
