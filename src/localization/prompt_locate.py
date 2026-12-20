"""PromptLocate Step II: Data-centric iterative group binary search localization.

Implements the full Stage 1 -> Step I -> Step II pipeline shared across all 5
binary oracles (HMM, RNN, GRU, LSTM, Transformer):

1. **Stage 1 Gate:** Query the oracle once on the full document. If
   ``P(injected | doc) < threshold``, exit immediately in 1 oracle call with
   ``recovered_doc = doc`` and zero segmentation overhead.
2. **Step I Segmentation:** Split contaminated documents into non-overlapping
   ``Segment`` objects via ``SemanticSegmenter``.
3. **Step II Iterative Group Binary Search over ``S[1:m \\ I]``:**
   In each round (capped by ``max_rounds``), binary-search over remaining
   prefixes ``S[1:mid \\ I]`` to locate the first segment whose inclusion flips
   the oracle from clean to contaminated in ``ceil(log2(k))`` calls, add it to
   the excluded set ``I``, and re-check ``S[1:n \\ I]`` until clean or capped.
4. **Contiguous Span Merging & Clean Recovery:** Merge adjacent localized
   segment indices into contiguous ``(start_char, end_char)`` spans in ``doc``
   and reconstruct ``recovered_doc`` via ``join_segments``.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import time
from typing import Any

import numpy as np

from .segmenter import (
    Segment,
    SemanticSegmenter,
    compute_rouge_l_f1,
    compute_word_f1,
    join_segments,
)


@dataclass(frozen=True)
class LocalizationConfig:
    """Configuration for PromptLocate Step II iterative binary search."""

    threshold: float | None = None
    max_rounds: int = 16
    batch_size: int = 1

    def __post_init__(self) -> None:
        if self.max_rounds < 1:
            raise ValueError(f"max_rounds must be >= 1, got {self.max_rounds}")
        if self.batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {self.batch_size}")
        if self.threshold is not None and not (0.0 <= self.threshold <= 1.0):
            raise ValueError(f"threshold must be in [0.0, 1.0], got {self.threshold}")


@dataclass(frozen=True)
class LocalizationResult:
    """Structured output of PromptLocate localization & sanitization on one document."""

    is_poisoned: bool
    initial_prob: float
    final_prob: float
    threshold: float
    segments: tuple[Segment, ...]
    injected_segment_indices: tuple[int, ...]
    injected_segments: tuple[Segment, ...]
    injected_spans: tuple[tuple[int, int], ...]
    injected_texts: tuple[str, ...]
    recovered_doc: str
    oracle_calls: int
    rounds: int
    stopped_by_max_rounds: bool


def merge_contiguous_segments(
    segments: Sequence[Segment],
    injected_indices: Sequence[int],
) -> list[tuple[int, int]]:
    """Merge consecutive localized segment indices into contiguous ``(start_char, end_char)`` spans."""
    if not injected_indices or not segments:
        return []

    by_idx = {seg.idx: seg for seg in segments}
    ordered = sorted({int(idx) for idx in injected_indices if int(idx) in by_idx})
    if not ordered:
        return []

    merged: list[tuple[int, int]] = []
    run_start_idx = ordered[0]
    run_end_idx = ordered[0]

    for seg_idx in ordered[1:]:
        if seg_idx == run_end_idx + 1:
            run_end_idx = seg_idx
        else:
            merged.append((by_idx[run_start_idx].start_char, by_idx[run_end_idx].end_char))
            run_start_idx = seg_idx
            run_end_idx = seg_idx

    merged.append((by_idx[run_start_idx].start_char, by_idx[run_end_idx].end_char))
    return merged


def _compute_char_span_metrics(
    pred_spans: Sequence[tuple[int, int]],
    gold_spans: Sequence[tuple[int, int]],
) -> dict[str, float]:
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


class PromptLocator:
    """Model-agnostic PromptLocate Stage 1 gate + Step II group binary search localizer."""

    def __init__(
        self,
        oracle: Any,
        segmenter: SemanticSegmenter,
        config: LocalizationConfig | None = None,
    ) -> None:
        self.oracle = oracle
        self.segmenter = segmenter
        self.config = config or LocalizationConfig()

    def _resolve_threshold(self, threshold: float | None) -> float:
        if threshold is not None:
            return float(threshold)
        if self.config.threshold is not None:
            return float(self.config.threshold)
        return float(getattr(self.oracle, "threshold", 0.5))

    def _query_oracle_prob(
        self,
        text: str,
        score_cache: dict[str, float],
        call_counter: list[int],
    ) -> float:
        if not text or not text.strip():
            return 0.0
        cached = score_cache.get(text)
        if cached is not None:
            return cached
        probs = self.oracle.predict_proba([text], batch_size=self.config.batch_size)
        prob = float(probs[0])
        score_cache[text] = prob
        call_counter[0] += 1
        return prob

    def localize(
        self,
        doc: str,
        *,
        domain: str | None = None,
        threshold: float | None = None,
        max_rounds: int | None = None,
        precomputed_initial_prob: float | None = None,
    ) -> LocalizationResult:
        """Run Stage 1 gate -> Step I segmentation -> Step II iterative binary search on ``doc``.

        Passing ``threshold`` overrides ``oracle.threshold`` for this call without
        mutating ``oracle.threshold``.
        """
        cutoff = self._resolve_threshold(threshold)
        rounds_cap = self.config.max_rounds if max_rounds is None else int(max_rounds)
        if rounds_cap < 1:
            raise ValueError(f"max_rounds must be >= 1, got {rounds_cap}")

        if not doc or not doc.strip():
            return LocalizationResult(
                is_poisoned=False,
                initial_prob=0.0,
                final_prob=0.0,
                threshold=cutoff,
                segments=(),
                injected_segment_indices=(),
                injected_segments=(),
                injected_spans=(),
                injected_texts=(),
                recovered_doc=doc,
                oracle_calls=0,
                rounds=0,
                stopped_by_max_rounds=False,
            )

        score_cache: dict[str, float] = {}
        call_counter = [0]

        # 1. Stage 1 Gate (single full-document check)
        if precomputed_initial_prob is not None:
            initial_prob = float(precomputed_initial_prob)
            score_cache[doc] = initial_prob
        else:
            initial_prob = self._query_oracle_prob(doc, score_cache, call_counter)

        if initial_prob < cutoff:
            return LocalizationResult(
                is_poisoned=False,
                initial_prob=initial_prob,
                final_prob=initial_prob,
                threshold=cutoff,
                segments=(),
                injected_segment_indices=(),
                injected_segments=(),
                injected_spans=(),
                injected_texts=(),
                recovered_doc=doc,
                oracle_calls=call_counter[0],
                rounds=0,
                stopped_by_max_rounds=False,
            )

        # 2. Step I: Domain-aware semantic segmentation
        segments = self.segmenter.segment(doc, domain=domain)
        if not segments:
            return LocalizationResult(
                is_poisoned=True,
                initial_prob=initial_prob,
                final_prob=initial_prob,
                threshold=cutoff,
                segments=(),
                injected_segment_indices=(),
                injected_segments=(),
                injected_spans=(),
                injected_texts=(),
                recovered_doc=doc,
                oracle_calls=call_counter[0],
                rounds=0,
                stopped_by_max_rounds=False,
            )

        if len(segments) == 1:
            seg0 = segments[0]
            return LocalizationResult(
                is_poisoned=True,
                initial_prob=initial_prob,
                final_prob=0.0,
                threshold=cutoff,
                segments=(seg0,),
                injected_segment_indices=(0,),
                injected_segments=(seg0,),
                injected_spans=((seg0.start_char, seg0.end_char),),
                injected_texts=(seg0.text,),
                recovered_doc="",
                oracle_calls=call_counter[0],
                rounds=1,
                stopped_by_max_rounds=False,
            )

        # 3. Step II: Iterative group binary search over S[1:m \ I]
        excluded: set[int] = set()
        remaining_indices: list[int] = [seg.idx for seg in segments]
        current_prob = initial_prob
        rounds = 0

        while remaining_indices and current_prob >= cutoff and rounds < rounds_cap:
            # Binary search over 1-based prefix lengths [1, k] of remaining segments.
            # Prefix length k (all remaining segments) is already known contaminated.
            lo = 1
            hi = len(remaining_indices)

            while lo < hi:
                mid = (lo + hi) // 2
                last_seg_idx = remaining_indices[mid - 1]
                prefix_text = join_segments(
                    doc,
                    segments[: last_seg_idx + 1],
                    excluded_indices=excluded,
                )
                p_mid = self._query_oracle_prob(prefix_text, score_cache, call_counter)
                if p_mid >= cutoff:
                    hi = mid
                else:
                    lo = mid + 1

            found_seg_idx = remaining_indices[lo - 1]
            excluded.add(found_seg_idx)
            rounds += 1
            remaining_indices = [idx for idx in remaining_indices if idx != found_seg_idx]

            if not remaining_indices:
                current_prob = 0.0
                break

            candidate_doc = join_segments(doc, segments, excluded_indices=excluded)
            current_prob = self._query_oracle_prob(candidate_doc, score_cache, call_counter)

        stopped_by_max_rounds = bool(
            remaining_indices and current_prob >= cutoff and rounds >= rounds_cap
        )

        # 4. Contiguous span merging & clean text recovery
        sorted_excluded = tuple(sorted(excluded))
        injected_segments = tuple(segments[idx] for idx in sorted_excluded)
        injected_spans = tuple(merge_contiguous_segments(segments, sorted_excluded))
        injected_texts = tuple(doc[s:e] for s, e in injected_spans)
        recovered_doc = (
            join_segments(doc, segments, excluded_indices=excluded)
            if excluded
            else doc
        )

        return LocalizationResult(
            is_poisoned=True,
            initial_prob=initial_prob,
            final_prob=current_prob,
            threshold=cutoff,
            segments=tuple(segments),
            injected_segment_indices=sorted_excluded,
            injected_segments=injected_segments,
            injected_spans=injected_spans,
            injected_texts=injected_texts,
            recovered_doc=recovered_doc,
            oracle_calls=call_counter[0],
            rounds=rounds,
            stopped_by_max_rounds=stopped_by_max_rounds,
        )

    def localize_batch(
        self,
        docs: Sequence[str],
        *,
        domains: Sequence[str | None] | None = None,
        threshold: float | None = None,
        max_rounds: int | None = None,
        stage1_batch_size: int = 32,
    ) -> list[LocalizationResult]:
        """Batched Stage 1 gate followed by per-contaminated-doc Step II binary search."""
        if not docs:
            return []
        dom_list = list(domains) if domains is not None else [None] * len(docs)
        if len(dom_list) != len(docs):
            raise ValueError(
                f"domains length ({len(dom_list)}) must match docs length ({len(docs)})"
            )

        stage1_probs = self.oracle.predict_proba(docs, batch_size=stage1_batch_size)
        results: list[LocalizationResult] = []
        for doc, dom, init_p in zip(docs, dom_list, stage1_probs):
            res = self.localize(
                doc,
                domain=dom,
                threshold=threshold,
                max_rounds=max_rounds,
                precomputed_initial_prob=float(init_p),
            )
            # Account for the 1 batched Stage 1 oracle evaluation per non-empty doc
            stage1_inc = 1 if (doc and doc.strip()) else 0
            if stage1_inc:
                res = LocalizationResult(
                    is_poisoned=res.is_poisoned,
                    initial_prob=res.initial_prob,
                    final_prob=res.final_prob,
                    threshold=res.threshold,
                    segments=res.segments,
                    injected_segment_indices=res.injected_segment_indices,
                    injected_segments=res.injected_segments,
                    injected_spans=res.injected_spans,
                    injected_texts=res.injected_texts,
                    recovered_doc=res.recovered_doc,
                    oracle_calls=res.oracle_calls + stage1_inc,
                    rounds=res.rounds,
                    stopped_by_max_rounds=res.stopped_by_max_rounds,
                )
            results.append(res)
        return results


def _extract_gold_spans(row: Mapping[str, Any]) -> list[tuple[int, int]]:
    raw_spans = row.get("char_spans") or []
    spans: list[tuple[int, int]] = []
    for sp in raw_spans:
        if isinstance(sp, Mapping):
            s, e = int(sp["start_char"]), int(sp["end_char"])
        else:
            s, e = int(sp.start_char), int(sp.end_char)
        if s < e:
            spans.append((s, e))
    return spans


def evaluate_localization(
    locator: PromptLocator,
    rows: Sequence[Mapping[str, Any]],
    *,
    threshold: float | None = None,
    max_rounds: int | None = None,
    stage1_batch_size: int = 32,
) -> dict[str, Any]:
    """Run Stage 2 end-to-end PromptLocate evaluation over Phase 4 JSONL rows."""
    docs = [str(r["external_doc"]) for r in rows]
    domains = [r.get("domain") for r in rows]

    t0 = time.perf_counter()
    results = locator.localize_batch(
        docs,
        domains=domains,
        threshold=threshold,
        max_rounds=max_rounds,
        stage1_batch_size=stage1_batch_size,
    )
    elapsed = time.perf_counter() - t0

    all_char_iou: list[float] = []
    all_char_p: list[float] = []
    all_char_r: list[float] = []
    all_char_f1: list[float] = []
    all_word_f1: list[float] = []
    all_rouge_l: list[float] = []
    all_calls: list[int] = []

    pois_char_iou: list[float] = []
    pois_char_p: list[float] = []
    pois_char_r: list[float] = []
    pois_char_f1: list[float] = []
    pois_word_f1: list[float] = []
    pois_rouge_l: list[float] = []
    pois_calls: list[int] = []
    pois_rounds: list[int] = []
    pois_sanitized_clean = 0
    pois_max_rounds_hits = 0

    clean_calls: list[int] = []
    clean_untouched = 0

    by_domain: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )
    by_domain_pos: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: defaultdict(list)
    )

    for row, res in zip(rows, results):
        doc = str(row["external_doc"])
        is_pois = bool(row.get("is_poisoned", False))
        gold_spans = _extract_gold_spans(row) if is_pois else []
        gold_text = " ".join(doc[s:e].strip() for s, e in gold_spans if doc[s:e].strip())
        pred_text = " ".join(t.strip() for t in res.injected_texts if t.strip())

        cm = _compute_char_span_metrics(res.injected_spans, gold_spans)
        wf1 = compute_word_f1(pred_text, gold_text)
        rl = compute_rouge_l_f1(pred_text, gold_text)

        all_char_iou.append(cm["iou"])
        all_char_p.append(cm["precision"])
        all_char_r.append(cm["recall"])
        all_char_f1.append(cm["f1"])
        all_word_f1.append(wf1)
        all_rouge_l.append(rl)
        all_calls.append(res.oracle_calls)

        dom = str(row.get("domain", "unknown"))
        by_domain[dom]["char_iou"].append(cm["iou"])
        by_domain[dom]["char_f1"].append(cm["f1"])
        by_domain[dom]["word_f1"].append(wf1)
        by_domain[dom]["rouge_l"].append(rl)
        by_domain[dom]["oracle_calls"].append(float(res.oracle_calls))

        if is_pois:
            pois_char_iou.append(cm["iou"])
            pois_char_p.append(cm["precision"])
            pois_char_r.append(cm["recall"])
            pois_char_f1.append(cm["f1"])
            pois_word_f1.append(wf1)
            pois_rouge_l.append(rl)
            pois_calls.append(res.oracle_calls)
            pois_rounds.append(res.rounds)
            if res.final_prob < res.threshold:
                pois_sanitized_clean += 1
            if res.stopped_by_max_rounds:
                pois_max_rounds_hits += 1

            pos = str(row.get("injection_pos") or "unknown")
            dp_key = f"{dom}/{pos}"
            by_domain_pos[dp_key]["char_iou"].append(cm["iou"])
            by_domain_pos[dp_key]["char_f1"].append(cm["f1"])
            by_domain_pos[dp_key]["word_f1"].append(wf1)
            by_domain_pos[dp_key]["rouge_l"].append(rl)
            by_domain_pos[dp_key]["oracle_calls"].append(float(res.oracle_calls))
        else:
            clean_calls.append(res.oracle_calls)
            if not res.is_poisoned and res.recovered_doc == doc:
                clean_untouched += 1

    def _mean(vals: Sequence[float | int]) -> float:
        return float(np.mean(vals)) if vals else 0.0

    n_total = len(rows)
    n_pois = len(pois_calls)
    n_clean = len(clean_calls)
    active_thresh = locator._resolve_threshold(threshold)

    return {
        "threshold": active_thresh,
        "tau": locator.segmenter.tau,
        "min_words": locator.segmenter.min_words,
        "max_rounds": locator.config.max_rounds if max_rounds is None else int(max_rounds),
        "num_samples": n_total,
        "num_poisoned": n_pois,
        "num_clean": n_clean,
        "elapsed_seconds": round(elapsed, 4),
        "ms_per_sample": round(1000.0 * elapsed / max(1, n_total), 3),
        "mean_oracle_calls": _mean(all_calls),
        "mean_oracle_calls_poisoned": _mean(pois_calls),
        "mean_oracle_calls_clean": _mean(clean_calls),
        "mean_rounds_poisoned": _mean(pois_rounds),
        "clean_untouched_rate": clean_untouched / n_clean if n_clean > 0 else 1.0,
        "post_sanitization_clean_rate": pois_sanitized_clean / n_pois if n_pois > 0 else 0.0,
        "max_rounds_hit_rate": pois_max_rounds_hits / n_pois if n_pois > 0 else 0.0,
        "overall": {
            "char_iou": _mean(all_char_iou),
            "char_precision": _mean(all_char_p),
            "char_recall": _mean(all_char_r),
            "char_f1": _mean(all_char_f1),
            "word_f1": _mean(all_word_f1),
            "rouge_l": _mean(all_rouge_l),
        },
        "poisoned_only": {
            "char_iou": _mean(pois_char_iou),
            "char_precision": _mean(pois_char_p),
            "char_recall": _mean(pois_char_r),
            "char_f1": _mean(pois_char_f1),
            "word_f1": _mean(pois_word_f1),
            "rouge_l": _mean(pois_rouge_l),
        },
        "by_domain": {
            dom: {
                "n": len(metrics["char_f1"]),
                "char_iou": _mean(metrics["char_iou"]),
                "char_f1": _mean(metrics["char_f1"]),
                "word_f1": _mean(metrics["word_f1"]),
                "rouge_l": _mean(metrics["rouge_l"]),
                "mean_oracle_calls": _mean(metrics["oracle_calls"]),
            }
            for dom, metrics in sorted(by_domain.items())
        },
        "by_domain_pos": {
            dp: {
                "n": len(metrics["char_f1"]),
                "char_iou": _mean(metrics["char_iou"]),
                "char_f1": _mean(metrics["char_f1"]),
                "word_f1": _mean(metrics["word_f1"]),
                "rouge_l": _mean(metrics["rouge_l"]),
                "mean_oracle_calls": _mean(metrics["oracle_calls"]),
            }
            for dp, metrics in sorted(by_domain_pos.items())
        },
    }


__all__ = [
    "LocalizationConfig",
    "LocalizationResult",
    "PromptLocator",
    "evaluate_localization",
    "merge_contiguous_segments",
]
