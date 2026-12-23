"""Unified CLI trainer for all IPI binary oracles (Transformer, RNN, LSTM, GRU, HMM).

Usage::

    python -m src.train --config configs/modernbert_base.yaml
    python -m src.train --config configs/modernbert_base.yaml --no-wandb --epochs 1
    python -m src.train --config configs/modernbert_base.yaml \\
        --train-path /content/drive/MyDrive/ipi/train.jsonl \\
        --val-path /content/drive/MyDrive/ipi/val.jsonl \\
        --output-dir /content/drive/MyDrive/ipi/checkpoints/modernbert_base
"""

from __future__ import annotations

import argparse
import math
import random
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from data_preprocessing import (
    OracleAugmentationConfig,
    OracleDataset,
    OraclePrefixTransform,
)
from data_preprocessing.io import read_jsonl
from models import (
    ExperimentLogger,
    TrainConfig,
    compute_binary_metrics,
    get_model_class,
    load_oracle,
    tune_threshold,
)


def set_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch (when installed) for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def build_datasets(cfg: TrainConfig) -> tuple[OracleDataset, OracleDataset]:
    """Build read-only train and val ``OracleDataset`` instances."""
    transform = (
        OraclePrefixTransform(
            OracleAugmentationConfig(
                min_injection_overlap=cfg.min_injection_overlap,
                min_prefix_chars=cfg.min_prefix_chars,
                snap_to_word_boundary=cfg.snap_to_word_boundary,
                include_isolated=cfg.include_isolated,
                benign_prefixes=cfg.benign_prefixes,
                seed=cfg.seed,
            )
        )
        if cfg.use_prefix_augmentation
        else None
    )
    train_ds = OracleDataset.from_jsonl(cfg.train_path, transform=transform)
    val_ds = OracleDataset.from_jsonl(cfg.val_path, transform=transform)
    return train_ds, val_ds


def _resolve_amp_dtype(precision: str, device: str) -> Any:
    """Select autocast dtype: bf16 on A100/Ampere+, fp16 on T4, None on CPU/fp32."""
    import torch

    mode = precision.strip().lower()
    if mode == "fp32" or not device.startswith("cuda"):
        return None
    if mode == "bf16":
        return torch.bfloat16
    if mode == "fp16":
        return torch.float16
    if mode == "auto":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    raise ValueError(f"Unsupported precision '{precision}'. Use auto, bf16, fp16, or fp32.")


def _cosine_lr_lambda(current_step: int, warmup_steps: int, total_steps: int) -> float:
    if current_step < warmup_steps:
        return float(current_step + 1) / float(max(1, warmup_steps))
    progress = float(current_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.0, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


def _evaluate_pytorch_loader(
    oracle: Any,
    loader: Any,
    amp_dtype: Any,
) -> tuple[list[int], list[float], float]:
    import torch

    oracle.eval_mode()
    all_labels: list[int] = []
    all_probs: list[float] = []
    total_loss = 0.0
    num_batches = 0

    with torch.inference_mode():
        for batch in loader:
            with torch.amp.autocast(
                device_type="cuda" if oracle.device.startswith("cuda") else "cpu",
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                loss, probs = oracle.forward_batch(batch)
            total_loss += float(loss.item())
            num_batches += 1
            all_labels.extend(batch["labels"].tolist())
            all_probs.extend(probs.detach().cpu().tolist())

    mean_loss = total_loss / max(1, num_batches)
    return all_labels, all_probs, mean_loss


def train_pytorch_oracle(
    oracle: Any,
    train_ds: OracleDataset,
    val_ds: OracleDataset,
    cfg: TrainConfig,
    logger: ExperimentLogger,
) -> Path:
    """Shared PyTorch training loop for Transformer, RNN, LSTM, and GRU oracles."""
    import torch
    from torch.utils.data import DataLoader

    output_dir = Path(cfg.output_dir)
    best_dir = output_dir / "best"
    output_dir.mkdir(parents=True, exist_ok=True)

    collate_fn = oracle.make_collate_fn()
    pin = oracle.device.startswith("cuda")
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        collate_fn=collate_fn,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.eval_batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=pin,
        collate_fn=collate_fn,
    )

    amp_dtype = _resolve_amp_dtype(cfg.precision, oracle.device)
    use_scaler = amp_dtype == torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    optimizer = torch.optim.AdamW(
        oracle.parameters(),
        lr=cfg.learning_rate,
        weight_decay=cfg.weight_decay,
    )
    steps_per_epoch = max(1, math.ceil(len(train_loader) / cfg.grad_accum_steps))
    total_steps = steps_per_epoch * cfg.epochs
    warmup_steps = int(total_steps * cfg.warmup_ratio)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lr_lambda=lambda step: _cosine_lr_lambda(step, warmup_steps, total_steps),
    )

    best_val_f1 = -1.0
    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, cfg.epochs + 1):
        oracle.train_mode()
        optimizer.zero_grad(set_to_none=True)
        running_loss = 0.0
        batch_count = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            with torch.amp.autocast(
                device_type="cuda" if oracle.device.startswith("cuda") else "cpu",
                dtype=amp_dtype,
                enabled=amp_dtype is not None,
            ):
                loss, _ = oracle.forward_batch(batch)
                scaled_loss = loss / cfg.grad_accum_steps

            scaler.scale(scaled_loss).backward()
            running_loss += float(loss.item())
            batch_count += 1

            is_update = (step_idx % cfg.grad_accum_steps == 0) or (step_idx == len(train_loader))
            if is_update:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(oracle.parameters(), cfg.max_grad_norm)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)
                scheduler.step()
                global_step += 1

        train_loss = running_loss / max(1, batch_count)
        val_labels, val_probs, val_loss = _evaluate_pytorch_loader(oracle, val_loader, amp_dtype)
        val_metrics = compute_binary_metrics(val_labels, val_probs, threshold=0.5)

        epoch_log = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/lr": float(scheduler.get_last_lr()[0]),
            "val/loss": val_loss,
            "val/f1": val_metrics["f1"],
            "val/precision": val_metrics["precision"],
            "val/recall": val_metrics["recall"],
            "val/fpr": val_metrics["fpr"],
            "val/auroc": val_metrics["auroc"],
        }
        logger.log(epoch_log, step=global_step)
        print(
            f"[Epoch {epoch}/{cfg.epochs}] "
            f"train_loss={train_loss:.4f} val_loss={val_loss:.4f} "
            f"val_f1={val_metrics['f1']:.4f} val_auroc={val_metrics['auroc']:.4f}"
        )

        if val_metrics["f1"] > best_val_f1:
            best_val_f1 = val_metrics["f1"]
            oracle.save_checkpoint(
                best_dir,
                metadata={
                    "best_epoch": epoch,
                    "val_f1_at_0_5": best_val_f1,
                    "train_config": cfg.to_dict(),
                },
            )

    # Reload best checkpoint and tune probability threshold on val split only.
    model_cls = get_model_class(cfg.model_type)
    best_oracle = model_cls.load_checkpoint(best_dir, device=oracle.device)
    val_labels, val_probs, _ = _evaluate_pytorch_loader(best_oracle, val_loader, amp_dtype)
    best_thresh, tuned_metrics = tune_threshold(val_labels, val_probs)
    best_oracle.threshold = best_thresh
    best_oracle.save_checkpoint(
        best_dir,
        metadata={
            "threshold": best_thresh,
            "val_metrics_tuned": tuned_metrics,
            "train_config": cfg.to_dict(),
            "wandb": logger.wandb_meta,
        },
    )

    if cfg.upload_checkpoint_to_wandb:
        logger.log_artifact(
            best_dir,
            name=f"{cfg.run_name}-best",
            artifact_type="model",
            metadata={
                "model_type": cfg.model_type,
                "tuned_threshold": best_thresh,
                "tuned_val_f1": tuned_metrics["f1"],
                "tuned_val_auroc": tuned_metrics["auroc"],
            },
        )

    elapsed = time.perf_counter() - t_start
    logger.log_summary(
        {
            "best_val_f1_at_0_5": best_val_f1,
            "tuned_threshold": best_thresh,
            "tuned_val_f1": tuned_metrics["f1"],
            "tuned_val_precision": tuned_metrics["precision"],
            "tuned_val_recall": tuned_metrics["recall"],
            "tuned_val_auroc": tuned_metrics["auroc"],
            "tuned_val_fpr": tuned_metrics["fpr"],
            "train_seconds": round(elapsed, 2),
            "checkpoint_dir": str(best_dir),
        }
    )
    print(
        f"Training complete in {elapsed:.1f}s | best_ckpt={best_dir} | "
        f"tuned_threshold={best_thresh:.2f} val_f1={tuned_metrics['f1']:.4f}"
    )
    return best_dir


def train_hmm_oracle(
    oracle: Any,
    val_ds: OracleDataset,
    cfg: TrainConfig,
    logger: ExperimentLogger,
) -> Path:
    """Closed-form supervised BIO HMM trainer using raw ``train.jsonl`` ``char_spans``."""
    output_dir = Path(cfg.output_dir)
    best_dir = output_dir / "best"
    output_dir.mkdir(parents=True, exist_ok=True)

    t_start = time.perf_counter()
    train_rows = read_jsonl(Path(cfg.train_path))
    fit_stats = oracle.fit(train_rows)

    val_texts = [item["text"] for item in val_ds]
    val_labels = [int(item["label"]) for item in val_ds]
    val_probs = oracle.predict_proba(val_texts)
    val_metrics_05 = compute_binary_metrics(val_labels, val_probs, threshold=0.5)

    logger.log(
        {
            "epoch": 1,
            "val/f1": val_metrics_05["f1"],
            "val/precision": val_metrics_05["precision"],
            "val/recall": val_metrics_05["recall"],
            "val/fpr": val_metrics_05["fpr"],
            "val/auroc": val_metrics_05["auroc"],
        },
        step=1,
    )

    best_thresh, tuned_metrics = tune_threshold(val_labels, val_probs)
    oracle.threshold = best_thresh
    oracle.save_checkpoint(
        best_dir,
        metadata={
            "threshold": best_thresh,
            "val_f1_at_0_5": val_metrics_05["f1"],
            "val_metrics_tuned": tuned_metrics,
            "fit_stats": fit_stats,
            "train_config": cfg.to_dict(),
            "wandb": logger.wandb_meta,
        },
    )

    if cfg.upload_checkpoint_to_wandb:
        logger.log_artifact(
            best_dir,
            name=f"{cfg.run_name}-best",
            artifact_type="model",
            metadata={
                "model_type": cfg.model_type,
                "tuned_threshold": best_thresh,
                "tuned_val_f1": tuned_metrics["f1"],
                "tuned_val_auroc": tuned_metrics["auroc"],
            },
        )

    elapsed = time.perf_counter() - t_start
    logger.log_summary(
        {
            "best_val_f1_at_0_5": val_metrics_05["f1"],
            "tuned_threshold": best_thresh,
            "tuned_val_f1": tuned_metrics["f1"],
            "tuned_val_precision": tuned_metrics["precision"],
            "tuned_val_recall": tuned_metrics["recall"],
            "tuned_val_auroc": tuned_metrics["auroc"],
            "tuned_val_fpr": tuned_metrics["fpr"],
            "vocab_size": fit_stats["vocab_size"],
            "train_seconds": round(elapsed, 2),
            "checkpoint_dir": str(best_dir),
        }
    )
    print(
        f"HMM fit complete in {elapsed:.2f}s | vocab={fit_stats['vocab_size']} "
        f"| best_ckpt={best_dir} | val_f1@0.50={val_metrics_05['f1']:.4f} "
        f"| tuned_threshold={best_thresh:.2f} val_f1={tuned_metrics['f1']:.4f}"
    )
    return best_dir


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an IPI binary oracle.")
    parser.add_argument("--config", type=Path, required=True, help="Path to YAML/JSON config.")
    parser.add_argument("--run-name", type=str, default=None)
    parser.add_argument("--train-path", type=str, default=None)
    parser.add_argument("--val-path", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional saved checkpoint directory to continue training from.",
    )
    parser.add_argument("--no-wandb", action="store_true", help="Disable W&B logging.")
    parser.add_argument(
        "--no-upload-checkpoint",
        action="store_true",
        help="Skip uploading the best checkpoint as a W&B Artifact (useful during sweeps).",
    )
    return parser.parse_args(argv)


def build_config_from_args(args: argparse.Namespace) -> TrainConfig:
    overrides: dict[str, Any] = {
        "run_name": args.run_name,
        "train_path": args.train_path,
        "val_path": args.val_path,
        "output_dir": args.output_dir,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_ratio": args.warmup_ratio,
        "grad_accum_steps": args.grad_accum_steps,
        "max_length": args.max_length,
        "seed": args.seed,
    }
    if args.no_wandb:
        overrides["use_wandb"] = False
    if args.no_upload_checkpoint:
        overrides["upload_checkpoint_to_wandb"] = False
    return TrainConfig.from_file(args.config, overrides=overrides)


def main(argv: Sequence[str] | None = None) -> Path:
    args = parse_args(argv)
    cfg = build_config_from_args(args)
    set_seed(cfg.seed)

    train_ds, val_ds = build_datasets(cfg)
    print(
        f"Loaded datasets | train={len(train_ds)} {train_ds.label_counts()} "
        f"| val={len(val_ds)} {val_ds.label_counts()}"
    )

    model_cls = get_model_class(cfg.model_type)
    logger = ExperimentLogger(cfg, Path(cfg.output_dir))
    try:
        if cfg.model_type.strip().lower() == "hmm":
            oracle = model_cls.from_config(cfg, device=args.device)
            return train_hmm_oracle(oracle, val_ds, cfg, logger)
        if args.resume_from is not None:
            print(f"Resuming weights from checkpoint -> {args.resume_from}")
            oracle = load_oracle(args.resume_from, device=args.device)
        else:
            oracle = model_cls.from_config(cfg, device=args.device)
        return train_pytorch_oracle(oracle, train_ds, val_ds, cfg, logger)
    finally:
        logger.finish()


if __name__ == "__main__":
    main()
