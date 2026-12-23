"""Supervised 3-state BIO Hidden Markov Model (HMM) oracle for IPI detection & localization.

Supports two complementary inference modes from the exact same trained parameters
(``log_start``, ``log_trans``, ``log_emit``):

1. **PromptLocate Binary Oracle (Forward algorithm — ``predict_proba`` / ``predict``):**
   Computes the exact sequence-level contamination probability::

       P(injected | x_{1:T}) = 1 - P(z_{1:T} = all O | x_{1:T})
                             = 1 - exp(log P(x_{1:T}, all O) - log P(x_{1:T}))

   Plugs directly into ``src/test.py`` and ``PromptLocator`` for a fair apples-to-apples
   comparison against ``BiRNN``, ``BiGRU``, ``BiLSTM``, and ``ModernBERT``.

2. **Direct Single-Pass Localization (Viterbi decoding — ``decode_tags`` / ``decode_spans``):**
   Finds the MAP state path ``argmax_z P(z_{1:T} | x_{1:T})`` in ``O(T * 9)`` CPU time and
   emits exact contiguous ``(start_char, end_char)`` injection spans without needing
   Step I segmentation or Step II binary search.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import time
from typing import Any

import numpy as np

from .base import register_model
from .config import TrainConfig
from .metrics import compute_binary_metrics

STATE_O: int = 0
STATE_B: int = 1
STATE_I: int = 2
NUM_STATES: int = 3
STATE_NAMES: tuple[str, str, str] = ("O", "B-INJ", "I-INJ")
UNK_TOKEN: str = "<UNK>"
UNK_ID: int = 0

_NEG_INF: float = -1e30
_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[^\w\s]")


def tokenize_with_offsets(text: str) -> list[tuple[int, int, str]]:
    """Tokenize ``text`` into ``(start_char, end_char, lower_token)`` tuples."""
    if not text:
        return []
    return [(m.start(), m.end(), m.group(0).lower()) for m in _TOKEN_RE.finditer(text)]


def _extract_char_spans(record: Mapping[str, Any]) -> list[tuple[int, int]]:
    raw = record.get("char_spans") or []
    spans: list[tuple[int, int]] = []
    for item in raw:
        if isinstance(item, Mapping):
            s = item.get("start_char", item.get("start"))
            e = item.get("end_char", item.get("end"))
            if s is not None and e is not None and int(e) > int(s):
                spans.append((int(s), int(e)))
        elif hasattr(item, "start_char") and hasattr(item, "end_char"):
            s, e = int(item.start_char), int(item.end_char)
            if e > s:
                spans.append((s, e))
        elif isinstance(item, (list, tuple)) and len(item) >= 2:
            s, e = int(item[0]), int(item[1])
            if e > s:
                spans.append((s, e))
    spans.sort()
    return spans


def _align_tokens_to_bio(
    tokens: Sequence[tuple[int, int, str]],
    char_spans: Sequence[tuple[int, int]],
) -> list[int]:
    """Align tokenized ``(start_char, end_char, tok)`` sequence to BIO state IDs."""
    if not tokens:
        return []
    if not char_spans:
        return [STATE_O] * len(tokens)

    tags: list[int] = []
    prev_span_idx = -1
    for tok_start, tok_end, _ in tokens:
        matched_span = -1
        for span_idx, (s, e) in enumerate(char_spans):
            if tok_start < e and tok_end > s:
                matched_span = span_idx
                break
        if matched_span == -1:
            tags.append(STATE_O)
            prev_span_idx = -1
        elif matched_span != prev_span_idx:
            tags.append(STATE_B)
            prev_span_idx = matched_span
        else:
            tags.append(STATE_I)
    return tags


def _logsumexp_1d(arr: np.ndarray) -> float:
    max_val = float(np.max(arr))
    if max_val <= _NEG_INF / 2.0:
        return _NEG_INF
    return max_val + float(np.log(np.sum(np.exp(arr - max_val))))


def _logsumexp_cols(mat: np.ndarray) -> np.ndarray:
    """Column-wise logsumexp over a 2D array of shape ``(num_states, num_states)``."""
    max_vals = np.max(mat, axis=0)
    out = np.full(mat.shape[1], _NEG_INF, dtype=np.float64)
    valid = max_vals > (_NEG_INF / 2.0)
    if np.any(valid):
        out[valid] = max_vals[valid] + np.log(
            np.sum(np.exp(mat[:, valid] - max_vals[valid]), axis=0)
        )
    return out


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


@register_model("hmm")
class HMMOracle:
    """Supervised 3-state BIO HMM oracle supporting Forward scoring and direct Viterbi decoding."""

    model_type: str = "hmm"

    def __init__(
        self,
        *,
        vocab_max_size: int = 20000,
        min_token_freq: int = 2,
        smoothing: float = 1.0,
        threshold: float = 0.5,
        vocab: Mapping[str, int] | None = None,
        log_start: np.ndarray | None = None,
        log_trans: np.ndarray | None = None,
        log_emit: np.ndarray | None = None,
    ) -> None:
        if smoothing <= 0.0:
            raise ValueError(f"smoothing must be > 0, got {smoothing}")

        self.vocab_max_size = int(vocab_max_size)
        self.min_token_freq = int(min_token_freq)
        self.smoothing = float(smoothing)
        self.threshold = float(threshold)
        self.device = "cpu"

        self.vocab: dict[str, int] = dict(vocab) if vocab is not None else {UNK_TOKEN: UNK_ID}
        self.log_start: np.ndarray | None = (
            np.asarray(log_start, dtype=np.float64) if log_start is not None else None
        )
        self.log_trans: np.ndarray | None = (
            np.asarray(log_trans, dtype=np.float64) if log_trans is not None else None
        )
        self.log_emit: np.ndarray | None = (
            np.asarray(log_emit, dtype=np.float64) if log_emit is not None else None
        )

    @classmethod
    def from_config(cls, cfg: TrainConfig, device: str | None = None) -> HMMOracle:
        """Instantiate an untrained ``HMMOracle`` from ``TrainConfig``."""
        del device  # HMM runs natively on CPU
        return cls(
            vocab_max_size=cfg.vocab_max_size,
            min_token_freq=cfg.hmm_min_token_freq,
            smoothing=cfg.hmm_smoothing,
        )

    @property
    def is_fitted(self) -> bool:
        return (
            self.log_start is not None
            and self.log_trans is not None
            and self.log_emit is not None
        )

    def _ensure_fitted(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.is_fitted:
            raise RuntimeError(
                "HMMOracle must be fitted (or loaded from checkpoint) before inference."
            )
        assert self.log_start is not None
        assert self.log_trans is not None
        assert self.log_emit is not None
        return self.log_start, self.log_trans, self.log_emit

    def fit(self, records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Fit ``log_start``, ``log_trans``, and ``log_emit`` in closed form from Phase 4 records.

        Each record must contain ``external_doc`` (str) and optionally ``char_spans``
        (list of ``[start_char, end_char]`` pairs).
        """
        tokenized_docs: list[list[tuple[int, int, str]]] = []
        tag_seqs: list[list[int]] = []
        token_counts: Counter[str] = Counter()

        for rec in records:
            doc = str(rec.get("external_doc", ""))
            toks = tokenize_with_offsets(doc)
            if not toks:
                continue
            spans = _extract_char_spans(rec)
            tags = _align_tokens_to_bio(toks, spans)
            tokenized_docs.append(toks)
            tag_seqs.append(tags)
            for _, _, tok in toks:
                token_counts[tok] += 1

        if not tokenized_docs:
            raise ValueError("Cannot fit HMMOracle on empty training records.")

        # Build vocabulary: <UNK> at index 0, then most frequent tokens >= min_token_freq
        max_real_tokens = max(1, self.vocab_max_size - 1)
        most_common = [
            tok
            for tok, cnt in token_counts.most_common()
            if cnt >= self.min_token_freq
        ][:max_real_tokens]
        vocab: dict[str, int] = {UNK_TOKEN: UNK_ID}
        for idx, tok in enumerate(most_common, start=1):
            vocab[tok] = idx
        self.vocab = vocab
        vocab_size = len(vocab)

        # Sufficient statistics
        start_counts = np.zeros(NUM_STATES, dtype=np.float64)
        trans_counts = np.zeros((NUM_STATES, NUM_STATES), dtype=np.float64)
        emit_counts = np.zeros((NUM_STATES, vocab_size), dtype=np.float64)

        for toks, tags in zip(tokenized_docs, tag_seqs):
            start_counts[tags[0]] += 1.0
            prev_tag = tags[0]
            emit_counts[prev_tag, vocab.get(toks[0][2], UNK_ID)] += 1.0
            for t in range(1, len(toks)):
                cur_tag = tags[t]
                trans_counts[prev_tag, cur_tag] += 1.0
                emit_counts[cur_tag, vocab.get(toks[t][2], UNK_ID)] += 1.0
                prev_tag = cur_tag

        alpha = self.smoothing

        # Valid start states: O and B-INJ only (a sequence cannot start in I-INJ)
        log_start = np.full(NUM_STATES, _NEG_INF, dtype=np.float64)
        valid_starts = [STATE_O, STATE_B]
        start_num = start_counts[valid_starts] + alpha
        log_start[valid_starts] = np.log(start_num / np.sum(start_num))

        # Valid transitions: O -> {O, B}; B -> {O, B, I}; I -> {O, B, I}
        log_trans = np.full((NUM_STATES, NUM_STATES), _NEG_INF, dtype=np.float64)
        valid_trans: dict[int, list[int]] = {
            STATE_O: [STATE_O, STATE_B],
            STATE_B: [STATE_O, STATE_B, STATE_I],
            STATE_I: [STATE_O, STATE_B, STATE_I],
        }
        for s_from, allowed in valid_trans.items():
            row_num = trans_counts[s_from, allowed] + alpha
            log_trans[s_from, allowed] = np.log(row_num / np.sum(row_num))

        # Emissions: Laplace/Dirichlet smoothing across all vocab_size entries (incl. <UNK>)
        emit_num = emit_counts + alpha
        log_emit = np.log(emit_num / np.sum(emit_num, axis=1, keepdims=True))

        self.log_start = log_start
        self.log_trans = log_trans
        self.log_emit = log_emit

        state_token_totals = emit_counts.sum(axis=1)
        return {
            "num_docs": len(tokenized_docs),
            "vocab_size": vocab_size,
            "tokens_O": int(state_token_totals[STATE_O]),
            "tokens_B_INJ": int(state_token_totals[STATE_B]),
            "tokens_I_INJ": int(state_token_totals[STATE_I]),
        }

    def _encode_tokens(self, tokens: Sequence[tuple[int, int, str]]) -> np.ndarray:
        vocab = self.vocab
        return np.fromiter(
            (vocab.get(tok, UNK_ID) for _, _, tok in tokens),
            dtype=np.int64,
            count=len(tokens),
        )

    def _forward_log_alpha(
        self,
        obs_ids: np.ndarray,
        log_start: np.ndarray,
        log_trans: np.ndarray,
        log_emit: np.ndarray,
    ) -> np.ndarray:
        """Compute Forward log-trellis ``alpha`` of shape ``(T, NUM_STATES)``."""
        t_len = len(obs_ids)
        alpha = np.full((t_len, NUM_STATES), _NEG_INF, dtype=np.float64)
        alpha[0] = log_start + log_emit[:, obs_ids[0]]
        for t in range(1, t_len):
            mat = alpha[t - 1, :, None] + log_trans
            alpha[t] = _logsumexp_cols(mat) + log_emit[:, obs_ids[t]]
        return alpha

    def _score_single_text(self, text: str) -> float:
        log_start, log_trans, log_emit = self._ensure_fitted()
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return 0.0

        obs_ids = self._encode_tokens(tokens)
        alpha = self._forward_log_alpha(obs_ids, log_start, log_trans, log_emit)
        log_total = _logsumexp_1d(alpha[-1])

        # Exact log P(x_{1:T}, z_{1:T} = all O)
        log_all_o = float(
            log_start[STATE_O]
            + np.sum(log_emit[STATE_O, obs_ids])
            + (len(obs_ids) - 1) * log_trans[STATE_O, STATE_O]
        )
        log_clean_post = min(0.0, log_all_o - log_total)
        # 1 - exp(log_clean_post) via -expm1 for numerical precision near 0
        prob = -math.expm1(log_clean_post)
        return float(min(1.0, max(0.0, prob)))

    def predict_proba(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
    ) -> np.ndarray:
        """Return contamination probabilities ``P(injected | text)`` in ``[0, 1]``."""
        del batch_size  # CPU sequence scoring has no GPU batch overhead
        self._ensure_fitted()
        if not texts:
            return np.empty((0,), dtype=np.float64)
        return np.asarray([self._score_single_text(str(t)) for t in texts], dtype=np.float64)

    def predict(
        self,
        texts: Sequence[str],
        batch_size: int = 32,
        threshold: float | None = None,
    ) -> list[int]:
        """Return binary verdicts ``0`` (clean) or ``1`` (injected)."""
        cutoff = self.threshold if threshold is None else float(threshold)
        probs = self.predict_proba(texts, batch_size=batch_size)
        return [1 if float(p) >= cutoff else 0 for p in probs]

    # ------------------------------------------------------------------
    # Direct Single-Pass Viterbi BIO Decoding
    # ------------------------------------------------------------------

    def decode_tags(
        self,
        text: str,
        *,
        inj_bias: float = 0.0,
    ) -> list[tuple[int, int, str, str]]:
        """Run Viterbi decoding and return ``(start_char, end_char, token, bio_label)`` tuples.

        Args:
            text: Input document string.
            inj_bias: Optional additive log-space bonus applied to ``B-INJ`` and ``I-INJ``
                emissions at each step (``0.0`` = pure MAP Viterbi; positive increases recall,
                negative increases precision).
        """
        log_start, log_trans, log_emit = self._ensure_fitted()
        tokens = tokenize_with_offsets(text)
        if not tokens:
            return []

        obs_ids = self._encode_tokens(tokens)
        t_len = len(obs_ids)

        bias_vec = np.array([0.0, float(inj_bias), float(inj_bias)], dtype=np.float64)
        dp = np.full((t_len, NUM_STATES), _NEG_INF, dtype=np.float64)
        backptr = np.zeros((t_len, NUM_STATES), dtype=np.int64)

        dp[0] = log_start + log_emit[:, obs_ids[0]] + bias_vec
        for t in range(1, t_len):
            scores = dp[t - 1, :, None] + log_trans
            best_prev = np.argmax(scores, axis=0)
            backptr[t] = best_prev
            dp[t] = scores[best_prev, np.arange(NUM_STATES)] + log_emit[:, obs_ids[t]] + bias_vec

        path = np.empty(t_len, dtype=np.int64)
        path[-1] = int(np.argmax(dp[-1]))
        for t in range(t_len - 2, -1, -1):
            path[t] = backptr[t + 1, path[t + 1]]

        return [
            (s, e, tok, STATE_NAMES[int(state_id)])
            for (s, e, tok), state_id in zip(tokens, path)
        ]

    def decode_spans(
        self,
        text: str,
        *,
        inj_bias: float = 0.0,
    ) -> list[tuple[int, int]]:
        """Return contiguous ``(start_char, end_char)`` spans decoded as ``B-INJ``/``I-INJ``."""
        tagged = self.decode_tags(text, inj_bias=inj_bias)
        spans: list[tuple[int, int]] = []
        run_start: int | None = None
        run_end: int | None = None

        for s, e, _, label in tagged:
            if label == "B-INJ":
                if run_start is not None and run_end is not None:
                    spans.append((run_start, run_end))
                run_start = s
                run_end = e
            elif label == "I-INJ":
                if run_start is None:
                    run_start = s
                run_end = e
            else:
                if run_start is not None and run_end is not None:
                    spans.append((run_start, run_end))
                    run_start = None
                    run_end = None

        if run_start is not None and run_end is not None:
            spans.append((run_start, run_end))
        return spans

    def evaluate_viterbi(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        inj_bias: float = 0.0,
    ) -> dict[str, Any]:
        """Evaluate direct single-pass Viterbi detection & localization on Phase 4 records.

        Returns metrics in the same schema as ``evaluate_localization`` in
        ``src/localization/prompt_locate.py`` for direct side-by-side comparison.
        """
        from localization.segmenter import compute_rouge_l_f1, compute_word_f1

        self._ensure_fitted()
        t0 = time.perf_counter()

        labels: list[int] = []
        preds: list[int] = []

        overall_metrics: dict[str, list[float]] = {
            "char_iou": [],
            "char_precision": [],
            "char_recall": [],
            "char_f1": [],
            "word_f1": [],
            "rouge_l": [],
        }
        poisoned_metrics: dict[str, list[float]] = {k: [] for k in overall_metrics}
        clean_untouched = 0
        num_clean = 0
        num_poisoned = 0

        for row in rows:
            doc = str(row.get("external_doc", ""))
            is_poisoned = bool(row.get("is_poisoned", False))
            gold_spans = _extract_char_spans(row)

            pred_spans = self.decode_spans(doc, inj_bias=inj_bias)
            pred_is_poisoned = len(pred_spans) > 0

            labels.append(1 if is_poisoned else 0)
            preds.append(1 if pred_is_poisoned else 0)

            char_m = _compute_char_span_metrics(pred_spans, gold_spans)
            pred_text = " ".join(doc[s:e].strip() for s, e in pred_spans if doc[s:e].strip())
            gold_text = " ".join(doc[s:e].strip() for s, e in gold_spans if doc[s:e].strip())
            wf1 = compute_word_f1(pred_text, gold_text)
            rl = compute_rouge_l_f1(pred_text, gold_text)

            rec_vals = {
                "char_iou": char_m["iou"],
                "char_precision": char_m["precision"],
                "char_recall": char_m["recall"],
                "char_f1": char_m["f1"],
                "word_f1": wf1,
                "rouge_l": rl,
            }
            for k, v in rec_vals.items():
                overall_metrics[k].append(v)

            if is_poisoned:
                num_poisoned += 1
                for k, v in rec_vals.items():
                    poisoned_metrics[k].append(v)
            else:
                num_clean += 1
                if not pred_spans:
                    clean_untouched += 1

        elapsed = time.perf_counter() - t0
        det_metrics = compute_binary_metrics(labels, [float(p) for p in preds], threshold=0.5)

        def _mean_dict(d: Mapping[str, list[float]]) -> dict[str, float]:
            return {k: float(np.mean(v)) if v else 0.0 for k, v in d.items()}

        return {
            "mode": "viterbi_direct",
            "inj_bias": float(inj_bias),
            "num_samples": len(rows),
            "num_poisoned": num_poisoned,
            "num_clean": num_clean,
            "elapsed_seconds": round(elapsed, 4),
            "ms_per_sample": round(1000.0 * elapsed / max(1, len(rows)), 3),
            "detection": {
                "f1": det_metrics["f1"],
                "precision": det_metrics["precision"],
                "recall": det_metrics["recall"],
                "fpr": det_metrics["fpr"],
                "accuracy": det_metrics["accuracy"],
            },
            "clean_untouched_rate": clean_untouched / max(1, num_clean),
            "overall": _mean_dict(overall_metrics),
            "poisoned_only": _mean_dict(poisoned_metrics),
        }

    # ------------------------------------------------------------------
    # Checkpoint Serialization
    # ------------------------------------------------------------------

    def save_checkpoint(
        self,
        output_dir: Path,
        metadata: Mapping[str, Any] | None = None,
    ) -> Path:
        """Persist HMM log-parameters, vocabulary, and ``oracle_meta.json``."""
        log_start, log_trans, log_emit = self._ensure_fitted()
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)

        np.savez(
            out / "hmm_params.npz",
            log_start=log_start,
            log_trans=log_trans,
            log_emit=log_emit,
        )
        (out / "vocab.json").write_text(
            json.dumps(self.vocab, ensure_ascii=False),
            encoding="utf-8",
        )

        meta: dict[str, Any] = {
            "model_type": self.model_type,
            "threshold": self.threshold,
            "vocab_size": len(self.vocab),
            "vocab_max_size": self.vocab_max_size,
            "min_token_freq": self.min_token_freq,
            "smoothing": self.smoothing,
        }
        if metadata:
            meta.update(metadata)
        (out / "oracle_meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        return out

    @classmethod
    def load_checkpoint(
        cls,
        checkpoint_dir: str | Path,
        device: str | None = None,
    ) -> HMMOracle:
        """Reload a saved ``HMMOracle`` checkpoint from disk."""
        del device
        ckpt = Path(checkpoint_dir)
        meta = json.loads((ckpt / "oracle_meta.json").read_text(encoding="utf-8"))
        vocab = json.loads((ckpt / "vocab.json").read_text(encoding="utf-8"))
        params = np.load(ckpt / "hmm_params.npz")
        return cls(
            vocab_max_size=int(meta.get("vocab_max_size", len(vocab))),
            min_token_freq=int(meta.get("min_token_freq", 2)),
            smoothing=float(meta.get("smoothing", 1.0)),
            threshold=float(meta.get("threshold", 0.5)),
            vocab=vocab,
            log_start=params["log_start"],
            log_trans=params["log_trans"],
            log_emit=params["log_emit"],
        )


__all__ = [
    "HMMOracle",
    "NUM_STATES",
    "STATE_B",
    "STATE_I",
    "STATE_NAMES",
    "STATE_O",
    "UNK_ID",
    "UNK_TOKEN",
    "tokenize_with_offsets",
]
