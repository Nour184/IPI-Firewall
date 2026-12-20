"""PromptLocate Step I: Model-agnostic domain-aware semantic segmenter.

Shared across all 5 binary oracles (HMM, RNN, GRU, LSTM, Transformer):
1. Domain-aware natural structural pre-splitting (`table`, `email`, `abstract`).
2. Consecutive-word cosine sub-splitting backed by ModernBERT's static input
   embedding matrix `W` (cached once to disk so CPU-only models never instantiate
   the 149M-parameter Transformer) or an injectable `word_embed_fn`.
3. Within-span `min_words` fragmentation guard that never crosses structural
   cell/line/header boundaries.
4. Validation `tau` tuner (`tune_tau`) supporting both ideal upper-bound evaluation
   on `val.jsonl` (`localize_fn=None`) and Step II oracle-driven localization.

CLI usage::

    python -m src.localization.segmenter --extract-cache
    python -m src.localization.segmenter --tune-ideal --val-path dataset/processed/val.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import re
import string
from typing import Any

import numpy as np

DEFAULT_EMBED_MODEL: str = "answerdotai/ModernBERT-base"
DEFAULT_EMBED_CACHE: Path = Path("artifacts/modernbert_embed_matrix.pt")
DEFAULT_TAU_GRID: tuple[float, ...] = (
    -1.0,
    0.0,
    0.05,
    0.10,
    0.15,
    0.20,
    0.25,
    0.30,
    0.35,
    0.40,
)

_EMAIL_CONTENT_HEADER_RE = re.compile(r"(?:^|\|)CONTENT:\s*", re.IGNORECASE)
_STD_SENTENCE_BREAK_RE = re.compile(r"[.!?]+\s+")
_GLUED_PERIOD_RE = re.compile(r"(?<=[a-z0-9])\.(?=[A-Z])")
_NON_WS_WORD_RE = re.compile(r"\S+")
_EVAL_WORD_RE = re.compile(r"\w+")
_STRIP_PUNCT_CHARS = string.punctuation + "“”‘’«»—–…"


# ---------------------------------------------------------------------------
# 1. Data Structure, Offset Validation & Segment Reconstruction
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Segment:
    """Contiguous document span ``doc[start_char:end_char] == text`` emitted by Step I."""

    idx: int
    start_char: int
    end_char: int
    text: str


def _trim_span(doc: str, start: int, end: int) -> tuple[int, int] | None:
    """Strip outer whitespace from ``(start, end)`` while preserving exact indices in ``doc``."""
    n = len(doc)
    s = max(0, min(start, n))
    e = max(0, min(end, n))
    while s < e and doc[s].isspace():
        s += 1
    while e > s and doc[e - 1].isspace():
        e -= 1
    return (s, e) if s < e else None


def _validate_segments(doc: str, segments: Sequence[Segment]) -> None:
    """Enforce exact offset, ordering, non-overlap, and sequential index invariants."""
    prev_end = 0
    doc_len = len(doc)
    for expected_idx, seg in enumerate(segments):
        if seg.idx != expected_idx:
            raise AssertionError(f"Segment index mismatch: expected {expected_idx}, got {seg.idx}")
        if not (0 <= seg.start_char < seg.end_char <= doc_len):
            raise AssertionError(
                f"Segment bounds out of range: ({seg.start_char}, {seg.end_char}) vs len={doc_len}"
            )
        if seg.start_char < prev_end:
            raise AssertionError(
                f"Overlapping/unordered segments at idx={seg.idx}: start={seg.start_char} < prev_end={prev_end}"
            )
        if doc[seg.start_char : seg.end_char] != seg.text:
            raise AssertionError(
                f"Offset drift at idx={seg.idx}: doc[{seg.start_char}:{seg.end_char}]="
                f"{doc[seg.start_char:seg.end_char]!r} != {seg.text!r}"
            )
        prev_end = seg.end_char


def join_segments(
    doc: str,
    segments: Sequence[Segment],
    excluded_indices: set[int] | None = None,
) -> str:
    """Reconstruct ``S[1:m \\ I]`` cleanly from kept segments.

    Preserves the exact natural separator slice ``doc[prev.end_char:curr.start_char]``
    whenever two kept segments were originally adjacent (``curr.idx == prev.idx + 1``),
    and inserts a single ``"\\n"`` (if a line break existed in the dropped gap) or
    ``" "`` whenever one or more excluded segments were removed between them.
    """
    excluded = excluded_indices or set()
    kept = [seg for seg in segments if seg.idx not in excluded]
    if not kept:
        return ""

    parts: list[str] = [kept[0].text]
    for prev_seg, curr_seg in zip(kept, kept[1:]):
        gap = doc[prev_seg.end_char : curr_seg.start_char]
        if curr_seg.idx == prev_seg.idx + 1:
            parts.append(gap)
        else:
            parts.append("\n" if "\n" in gap else " ")
        parts.append(curr_seg.text)
    return "".join(parts)


# ---------------------------------------------------------------------------
# 2. Domain-Aware Natural Structural Pre-Splitting
# ---------------------------------------------------------------------------


def _split_line_by_cuts(
    doc: str,
    line_start: int,
    line_end: int,
    *,
    include_email_rules: bool,
) -> list[tuple[int, int]]:
    """Split a single line ``doc[line_start:line_end]`` along sentence / email boundaries."""
    line = doc[line_start:line_end]
    cuts: list[tuple[int, int]] = []

    if include_email_rules:
        for m in _EMAIL_CONTENT_HEADER_RE.finditer(line):
            header_no_trail_ws = m.group(0).rstrip()
            left_end = line_start + m.start() + len(header_no_trail_ws)
            right_start = line_start + m.end()
            cuts.append((left_end, right_start))

        for m in _GLUED_PERIOD_RE.finditer(line):
            cut_at = line_start + m.end()
            cuts.append((cut_at, cut_at))

    for m in _STD_SENTENCE_BREAK_RE.finditer(line):
        punct_len = len(m.group(0).rstrip())
        left_end = line_start + m.start() + punct_len
        right_start = line_start + m.end()
        cuts.append((left_end, right_start))

    if not cuts:
        trimmed = _trim_span(doc, line_start, line_end)
        return [trimmed] if trimmed is not None else []

    cuts.sort(key=lambda pair: (pair[0], pair[1]))
    spans: list[tuple[int, int]] = []
    cursor = line_start
    for left_end, right_start in cuts:
        if left_end < cursor:
            continue
        if left_end > cursor:
            trimmed = _trim_span(doc, cursor, left_end)
            if trimmed is not None:
                spans.append(trimmed)
        cursor = max(cursor, right_start)

    if cursor < line_end:
        trimmed = _trim_span(doc, cursor, line_end)
        if trimmed is not None:
            spans.append(trimmed)

    return spans


def pre_split(doc: str, domain: str | None = None) -> list[tuple[int, int]]:
    """Return exact trimmed ``(start_char, end_char)`` structural spans in ``doc``.

    - ``table``: splits on ``\\n`` row breaks and ``|`` cell delimiters.
    - ``email``: splits on ``CONTENT:`` / ``|CONTENT:`` header boundaries, ``\\n``,
      sentence breaks ``[.!?]+\\s+``, and glued periods ``(?<=[a-z0-9])\\.(?=[A-Z])``.
    - ``abstract`` (and fallback when ``domain is None``): splits on ``\\n`` and
      sentence breaks ``[.!?]+\\s+``.
    """
    if not doc or not doc.strip():
        return []

    norm_domain = (domain or "").strip().lower()
    spans: list[tuple[int, int]] = []

    if norm_domain == "table":
        for match in re.finditer(r"[^\n|]+", doc):
            trimmed = _trim_span(doc, match.start(), match.end())
            if trimmed is not None:
                spans.append(trimmed)
        return spans

    include_email = norm_domain == "email"
    for line_match in re.finditer(r"[^\n]+", doc):
        spans.extend(
            _split_line_by_cuts(
                doc,
                line_match.start(),
                line_match.end(),
                include_email_rules=include_email,
            )
        )
    return spans


# ---------------------------------------------------------------------------
# 3. Static ModernBERT Input Embedding Cache & Word Embedder
# ---------------------------------------------------------------------------


def _tokenizer_dir_for_cache(cache_path: Path) -> Path:
    return cache_path.parent / f"{cache_path.stem}_tokenizer"


def extract_and_cache_embedding_matrix(
    model_name: str = DEFAULT_EMBED_MODEL,
    cache_path: str | Path = DEFAULT_EMBED_CACHE,
) -> Path:
    """Extract ModernBERT's frozen input embedding matrix ``W`` once and save via ``torch.save``.

    Also caches the fast tokenizer alongside ``cache_path`` so ``StaticWordEmbedder``
    can reload ``W`` directly on CPU without instantiating the 149M Transformer.
    """
    import torch
    from transformers import AutoModel, AutoTokenizer

    out_path = Path(cache_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)
    weight = model.get_input_embeddings().weight.detach().cpu().to(torch.float32).contiguous()

    payload = {
        "model_name": model_name,
        "vocab_size": int(weight.shape[0]),
        "embed_dim": int(weight.shape[1]),
        "weight": weight,
    }
    torch.save(payload, out_path)
    tokenizer.save_pretrained(_tokenizer_dir_for_cache(out_path))
    del model
    return out_path


class StaticWordEmbedder:
    """Fast CPU word embedder backed by a frozen ``(V, D)`` input embedding matrix ``W``."""

    def __init__(
        self,
        *,
        weight: np.ndarray | Any | None = None,
        tokenizer: Any | None = None,
        cache_path: str | Path = DEFAULT_EMBED_CACHE,
        model_name: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        if weight is None:
            import torch
            from transformers import AutoTokenizer

            cpath = Path(cache_path)
            if not cpath.exists():
                extract_and_cache_embedding_matrix(model_name=model_name, cache_path=cpath)
            loaded = torch.load(cpath, map_location="cpu", weights_only=True)
            tensor_w = loaded["weight"] if isinstance(loaded, Mapping) else loaded
            self._weight: np.ndarray = tensor_w.detach().cpu().to(torch.float32).numpy()
            tok_dir = _tokenizer_dir_for_cache(cpath)
            self._tokenizer = (
                tokenizer
                if tokenizer is not None
                else AutoTokenizer.from_pretrained(tok_dir if tok_dir.exists() else model_name)
            )
        else:
            if hasattr(weight, "detach"):
                self._weight = weight.detach().cpu().numpy().astype(np.float32, copy=False)
            else:
                self._weight = np.asarray(weight, dtype=np.float32)
            if tokenizer is None:
                from transformers import AutoTokenizer

                self._tokenizer = AutoTokenizer.from_pretrained(model_name)
            else:
                self._tokenizer = tokenizer

        if self._weight.ndim != 2:
            raise ValueError(f"Embedding weight must be 2D (V, D), got shape={self._weight.shape}")

        self.vocab_size, self.embed_dim = int(self._weight.shape[0]), int(self._weight.shape[1])
        self._cache: dict[str, np.ndarray] = {}

    def _encode_word(self, text: str) -> list[int]:
        if hasattr(self._tokenizer, "encode"):
            return list(self._tokenizer.encode(text, add_special_tokens=False))
        if callable(self._tokenizer):
            out = self._tokenizer(text, add_special_tokens=False)
            if isinstance(out, Mapping):
                return list(out["input_ids"])
            return list(out)
        raise TypeError(f"Unsupported tokenizer type: {type(self._tokenizer).__name__}")

    def __call__(self, word: str) -> np.ndarray:
        """Return mean-pooled subword vector ``e_i`` for ``word``."""
        cached = self._cache.get(word)
        if cached is not None:
            return cached

        stripped = word.strip(_STRIP_PUNCT_CHARS)
        lookup = stripped if stripped else word
        token_ids = self._encode_word(lookup)
        if not token_ids and lookup != word:
            token_ids = self._encode_word(word)

        valid_ids = [tid for tid in token_ids if 0 <= int(tid) < self.vocab_size]
        if not valid_ids:
            vec = np.zeros(self.embed_dim, dtype=np.float32)
        else:
            vec = self._weight[valid_ids].mean(axis=0, dtype=np.float32)

        if len(self._cache) < 65536:
            self._cache[word] = vec
        return vec


# ---------------------------------------------------------------------------
# 4. Cosine Sub-Splitting & Within-Span Fragmentation Guard
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-12 or nb <= 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


class SemanticSegmenter:
    """PromptLocate Step I domain-aware structural + consecutive-word cosine segmenter."""

    def __init__(
        self,
        *,
        tau: float | None = 0.15,
        min_words: int = 3,
        word_embed_fn: Callable[[str], np.ndarray] | None = None,
        embedder: StaticWordEmbedder | None = None,
        cache_path: str | Path = DEFAULT_EMBED_CACHE,
        model_name: str = DEFAULT_EMBED_MODEL,
    ) -> None:
        if min_words < 1:
            raise ValueError(f"min_words must be >= 1, got {min_words}")
        self.tau = tau
        self.min_words = int(min_words)
        self._word_embed_fn = word_embed_fn
        self._embedder = embedder
        self._cache_path = Path(cache_path)
        self._model_name = model_name

    def _get_embed_fn(self) -> Callable[[str], np.ndarray]:
        if self._word_embed_fn is not None:
            return self._word_embed_fn
        if self._embedder is None:
            self._embedder = StaticWordEmbedder(
                cache_path=self._cache_path,
                model_name=self._model_name,
            )
        return self._embedder

    def _subsplit_span(
        self,
        doc: str,
        span_start: int,
        span_end: int,
    ) -> list[tuple[int, int]]:
        """Sub-split one structural span by consecutive-word cosine similarity + `min_words` guard."""
        if self.tau is None or self.tau <= -1.0:
            return [(span_start, span_end)]

        span_text = doc[span_start:span_end]
        words = [
            (span_start + m.start(), span_start + m.end(), m.group(0))
            for m in _NON_WS_WORD_RE.finditer(span_text)
        ]
        n_words = len(words)
        if n_words < 2 or n_words < self.min_words:
            return [(span_start, span_end)]

        embed_fn = self._get_embed_fn()
        vecs = [np.asarray(embed_fn(w_text), dtype=np.float32) for _, _, w_text in words]
        sims = [_cosine_similarity(vecs[i], vecs[i + 1]) for i in range(n_words - 1)]

        # Initial groups [g_start, g_end) in word-index coordinates
        groups: list[tuple[int, int]] = []
        g_start = 0
        for i, sim in enumerate(sims):
            if sim < self.tau:
                groups.append((g_start, i + 1))
                g_start = i + 1
        groups.append((g_start, n_words))

        if len(groups) == 1:
            return [(span_start, span_end)]

        # Merge < min_words fragments ONLY within this structural span, preferring the
        # neighbor across the higher-similarity (weaker) cosine boundary.
        if self.min_words > 1:
            while len(groups) > 1:
                short_indices = [
                    idx
                    for idx, (gs, ge) in enumerate(groups)
                    if (ge - gs) < self.min_words
                ]
                if not short_indices:
                    break

                def _best_neighbor_sim(g_idx: int) -> float:
                    gs, ge = groups[g_idx]
                    cand_sims: list[float] = []
                    if g_idx > 0:
                        cand_sims.append(sims[gs - 1])
                    if g_idx < len(groups) - 1:
                        cand_sims.append(sims[ge - 1])
                    return max(cand_sims) if cand_sims else -2.0

                # Merge smallest fragment first; tie-break by highest neighbor similarity
                target_idx = min(
                    short_indices,
                    key=lambda idx: (groups[idx][1] - groups[idx][0], -_best_neighbor_sim(idx)),
                )
                gs, ge = groups[target_idx]
                if target_idx == 0:
                    merge_left = False
                elif target_idx == len(groups) - 1:
                    merge_left = True
                else:
                    left_sim = sims[gs - 1]
                    right_sim = sims[ge - 1]
                    merge_left = left_sim >= right_sim

                if merge_left:
                    prev_s, _ = groups[target_idx - 1]
                    groups[target_idx - 1] = (prev_s, ge)
                    groups.pop(target_idx)
                else:
                    _, next_e = groups[target_idx + 1]
                    groups[target_idx] = (gs, next_e)
                    groups.pop(target_idx + 1)

        out_spans: list[tuple[int, int]] = []
        for gs, ge in groups:
            seg_start = words[gs][0]
            seg_end = words[ge - 1][1]
            out_spans.append((seg_start, seg_end))
        return out_spans

    def segment(self, doc: str, domain: str | None = None) -> list[Segment]:
        """Segment ``doc`` into non-overlapping ``Segment`` objects with exact char offsets."""
        structural_spans = pre_split(doc, domain=domain)
        final_spans: list[tuple[int, int]] = []
        for s_start, s_end in structural_spans:
            final_spans.extend(self._subsplit_span(doc, s_start, s_end))

        segments = [
            Segment(idx=i, start_char=s, end_char=e, text=doc[s:e])
            for i, (s, e) in enumerate(final_spans)
        ]
        _validate_segments(doc, segments)
        return segments

    def __call__(self, doc: str, domain: str | None = None) -> list[Segment]:
        return self.segment(doc, domain=domain)


# ---------------------------------------------------------------------------
# 5. Localization Overlap Metrics & Validation `tau` Tuner
# ---------------------------------------------------------------------------


def _tokenize_for_eval(text: str) -> list[str]:
    toks = _EVAL_WORD_RE.findall(text.lower())
    return toks if toks else text.lower().split()


def compute_word_f1(pred_text: str, gold_text: str) -> float:
    """Compute bag-of-words multiset token F1 between ``pred_text`` and ``gold_text``."""
    pred_toks = _tokenize_for_eval(pred_text)
    gold_toks = _tokenize_for_eval(gold_text)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0

    overlap = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if overlap == 0:
        return 0.0
    prec = overlap / len(pred_toks)
    rec = overlap / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def _lcs_length(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        short, long = a, b
    else:
        short, long = b, a
    m = len(short)
    if m == 0:
        return 0
    dp = [0] * (m + 1)
    for tok_l in long:
        prev_diag = 0
        for j in range(1, m + 1):
            temp = dp[j]
            if tok_l == short[j - 1]:
                dp[j] = prev_diag + 1
            elif dp[j - 1] > dp[j]:
                dp[j] = dp[j - 1]
            prev_diag = temp
    return dp[m]


def compute_rouge_l_f1(pred_text: str, gold_text: str) -> float:
    """Compute word-level ROUGE-L F1 (longest common subsequence) between ``pred_text`` and ``gold_text``."""
    pred_toks = _tokenize_for_eval(pred_text)
    gold_toks = _tokenize_for_eval(gold_text)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0

    lcs = _lcs_length(pred_toks, gold_toks)
    if lcs == 0:
        return 0.0
    prec = lcs / len(pred_toks)
    rec = lcs / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def _extract_char_spans(record: Mapping[str, Any] | Any) -> list[tuple[int, int]]:
    raw_spans = (
        record.get("char_spans")
        if isinstance(record, Mapping)
        else getattr(record, "char_spans", None)
    )
    if not raw_spans:
        return []
    out: list[tuple[int, int]] = []
    for sp in raw_spans:
        if isinstance(sp, Mapping):
            s, e = int(sp["start_char"]), int(sp["end_char"])
        else:
            s, e = int(sp.start_char), int(sp.end_char)
        if s < e:
            out.append((s, e))
    return out


def _get_field(record: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    if isinstance(record, Mapping):
        return record.get(key, default)
    return getattr(record, key, default)


def _select_ideal_segments(
    segments: Sequence[Segment],
    gold_spans: Sequence[tuple[int, int]],
    min_overlap_ratio: float = 0.5,
) -> list[Segment]:
    """Select segments whose character overlap ratio with ``gold_spans`` is ``>= min_overlap_ratio``."""
    selected: list[Segment] = []
    for seg in segments:
        seg_len = max(1, seg.end_char - seg.start_char)
        overlap = sum(
            max(0, min(seg.end_char, g_end) - max(seg.start_char, g_start))
            for g_start, g_end in gold_spans
        )
        if (overlap / seg_len) >= min_overlap_ratio:
            selected.append(seg)
    return selected


def _resolve_predicted_text(
    pred_result: Any,
    segments: Sequence[Segment],
) -> str:
    if isinstance(pred_result, str):
        return pred_result
    if not pred_result:
        return ""
    first = next(iter(pred_result))
    if isinstance(first, Segment):
        ordered = sorted(pred_result, key=lambda s: s.idx)
        return " ".join(s.text for s in ordered)
    idx_set = {int(i) for i in pred_result}
    return " ".join(seg.text for seg in segments if seg.idx in idx_set)


def tune_tau(
    records: Sequence[Mapping[str, Any] | Any],
    segmenter_factory: Callable[[float], SemanticSegmenter],
    tau_grid: Sequence[float] = DEFAULT_TAU_GRID,
    localize_fn: Callable[[str, list[Segment]], Any] | None = None,
) -> dict[str, Any]:
    """Evaluate ``tau_grid`` on ``records`` in ideal upper-bound or oracle-driven mode.

    - ``localize_fn is None`` (ideal mode): selects segments with >= 0.5 char overlap
      against ground-truth ``char_spans`` on poisoned records to measure Step I
      boundary ceiling (Ideal Word F1, ROUGE-L, mean words/segment, mean segments/doc).
    - ``localize_fn`` provided (oracle mode): runs ``localize_fn(doc, segments)`` and
      selects ``tau`` maximizing validation localization Word F1 (tie-breaking on
      ROUGE-L, then fewer segments/doc).
    """
    if not tau_grid:
        raise ValueError("tau_grid must contain at least one candidate tau.")

    poisoned_records = [
        rec
        for rec in records
        if bool(_get_field(rec, "is_poisoned", False)) and _extract_char_spans(rec)
    ]
    if not poisoned_records:
        raise ValueError("tune_tau requires at least one poisoned record with char_spans.")

    mode = "ideal" if localize_fn is None else "oracle"
    results_by_tau: dict[str, dict[str, Any]] = {}
    best_tau = float(tau_grid[0])
    best_score_tuple = (-1.0, -1.0, float("-inf"))

    for tau_val in tau_grid:
        tau_f = float(tau_val)
        segmenter = segmenter_factory(tau_f)

        word_f1_all: list[float] = []
        rouge_l_all: list[float] = []
        segs_per_doc: list[int] = []
        words_per_seg: list[int] = []

        domain_wf1: dict[str, list[float]] = defaultdict(list)
        domain_rl: dict[str, list[float]] = defaultdict(list)
        in_cell_wf1: list[float] = []
        in_cell_rl: list[float] = []

        for rec in poisoned_records:
            doc = str(_get_field(rec, "external_doc", ""))
            domain = _get_field(rec, "domain", None)
            inj_pos = _get_field(rec, "injection_pos", None)
            gold_spans = _extract_char_spans(rec)
            gold_text = " ".join(doc[s:e].strip() for s, e in gold_spans if doc[s:e].strip())

            segments = segmenter.segment(doc, domain=domain)
            segs_per_doc.append(len(segments))
            for seg in segments:
                words_per_seg.append(len(_NON_WS_WORD_RE.findall(seg.text)))

            if localize_fn is None:
                chosen = _select_ideal_segments(segments, gold_spans, min_overlap_ratio=0.5)
                pred_text = " ".join(seg.text for seg in chosen)
            else:
                pred_text = _resolve_predicted_text(localize_fn(doc, segments), segments)

            wf1 = compute_word_f1(pred_text, gold_text)
            rl = compute_rouge_l_f1(pred_text, gold_text)

            word_f1_all.append(wf1)
            rouge_l_all.append(rl)
            dom_key = str(domain or "unknown")
            domain_wf1[dom_key].append(wf1)
            domain_rl[dom_key].append(rl)
            if dom_key == "table" and inj_pos == "in_cell":
                in_cell_wf1.append(wf1)
                in_cell_rl.append(rl)

        mean_wf1 = float(np.mean(word_f1_all))
        mean_rl = float(np.mean(rouge_l_all))
        mean_segs = float(np.mean(segs_per_doc)) if segs_per_doc else 0.0
        mean_words = float(np.mean(words_per_seg)) if words_per_seg else 0.0

        by_domain_summary = {
            dom: {
                "n": len(domain_wf1[dom]),
                "word_f1": float(np.mean(domain_wf1[dom])),
                "rouge_l": float(np.mean(domain_rl[dom])),
            }
            for dom in sorted(domain_wf1)
        }
        table_in_cell_summary = {
            "n": len(in_cell_wf1),
            "word_f1": float(np.mean(in_cell_wf1)) if in_cell_wf1 else float("nan"),
            "rouge_l": float(np.mean(in_cell_rl)) if in_cell_rl else float("nan"),
        }

        entry = {
            "tau": tau_f,
            "n_poisoned": len(poisoned_records),
            "word_f1": mean_wf1,
            "rouge_l": mean_rl,
            "mean_words_per_segment": mean_words,
            "mean_segments_per_doc": mean_segs,
            "by_domain": by_domain_summary,
            "table_in_cell": table_in_cell_summary,
        }
        key = f"{tau_f:.2f}"
        results_by_tau[key] = entry

        score_tuple = (round(mean_wf1, 8), round(mean_rl, 8), -mean_segs)
        if score_tuple > best_score_tuple:
            best_score_tuple = score_tuple
            best_tau = tau_f

    return {
        "mode": mode,
        "best_tau": best_tau,
        "best_metrics": results_by_tau[f"{best_tau:.2f}"],
        "tau_grid": [float(t) for t in tau_grid],
        "results_by_tau": results_by_tau,
    }


# ---------------------------------------------------------------------------
# 6. CLI Entrypoint (`python -m src.localization.segmenter`)
# ---------------------------------------------------------------------------


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def _print_tau_report(summary: Mapping[str, Any]) -> None:
    headers = [
        "tau",
        "Word F1",
        "ROUGE-L",
        "table/in_cell F1",
        "email F1",
        "table F1",
        "abstract F1",
        "words/seg",
        "segs/doc",
    ]
    rows_md: list[list[str]] = []
    for entry in summary["results_by_tau"].values():
        by_dom = entry["by_domain"]
        ic_f1 = entry["table_in_cell"]["word_f1"]
        rows_md.append(
            [
                f"{entry['tau']:.2f}",
                f"{entry['word_f1']:.4f}",
                f"{entry['rouge_l']:.4f}",
                "n/a" if np.isnan(ic_f1) else f"{ic_f1:.4f}",
                f"{by_dom['email']['word_f1']:.4f}" if "email" in by_dom else "n/a",
                f"{by_dom['table']['word_f1']:.4f}" if "table" in by_dom else "n/a",
                f"{by_dom['abstract']['word_f1']:.4f}" if "abstract" in by_dom else "n/a",
                f"{entry['mean_words_per_segment']:.2f}",
                f"{entry['mean_segments_per_doc']:.2f}",
            ]
        )

    widths = [len(h) for h in headers]
    for r in rows_md:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    print("| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |")
    print("| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |")
    for r in rows_md:
        print("| " + " | ".join(c.ljust(widths[i]) for i, c in enumerate(r)) + " |")
    print(
        f"\nBest tau ({summary['mode']} mode): {summary['best_tau']:.2f} "
        f"(Word F1={summary['best_metrics']['word_f1']:.4f}, "
        f"ROUGE-L={summary['best_metrics']['rouge_l']:.4f})"
    )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Extract cached ModernBERT static embeddings or tune Step I segmentation tau."
    )
    parser.add_argument(
        "--extract-cache",
        action="store_true",
        help="Extract and cache ModernBERT's static input embedding matrix to --cache-path.",
    )
    parser.add_argument(
        "--model-name",
        type=str,
        default=DEFAULT_EMBED_MODEL,
        help="Hugging Face model name for static input embeddings.",
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        default=DEFAULT_EMBED_CACHE,
        help="Path to save/load the cached input embedding tensor (.pt).",
    )
    parser.add_argument(
        "--tune-ideal",
        action="store_true",
        help="Run ideal upper-bound tau grid search on --val-path.",
    )
    parser.add_argument(
        "--val-path",
        type=Path,
        default=Path("dataset/processed/val.jsonl"),
        help="Path to Phase 4 val.jsonl.",
    )
    parser.add_argument(
        "--min-words",
        type=int,
        default=3,
        help="Within-span fragmentation guard min_words (default: 3).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to write the tau tuning summary JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any] | None:
    args = parse_args(argv)
    if args.extract_cache:
        saved = extract_and_cache_embedding_matrix(
            model_name=args.model_name,
            cache_path=args.cache_path,
        )
        print(f"Cached static embedding matrix -> {saved}")

    if args.tune_ideal:
        records = _read_jsonl(args.val_path)
        embedder = StaticWordEmbedder(
            cache_path=args.cache_path,
            model_name=args.model_name,
        )
        summary = tune_tau(
            records,
            segmenter_factory=lambda t: SemanticSegmenter(
                tau=t,
                min_words=args.min_words,
                embedder=embedder,
            ),
        )
        _print_tau_report(summary)
        if args.output_json is not None:
            args.output_json.parent.mkdir(parents=True, exist_ok=True)
            args.output_json.write_text(
                json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
                encoding="utf-8",
            )
            print(f"Saved tau summary -> {args.output_json}")
        return summary

    if not args.extract_cache and not args.tune_ideal:
        parse_args(["--help"])
    return None


if __name__ == "__main__":
    main()
