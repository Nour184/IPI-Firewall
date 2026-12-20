"""Standalone diagnostic audit script for IPI binary oracles (shortcuts, residue, OOD).

Tests implemented:
    0. Dumb-Baseline CPU Probes (train.jsonl -> test.jsonl):
       - 5-feature structural LogisticRegression
       - Word/bigram TF-IDF (max_features=20,000) + LogisticRegression
    1. test.jsonl Stratified Slice Breakdown (Oracle):
       - Overall test/full (n=1,000) and test/1to1 (n=500)
       - Poisoned Recall & FNR by (domain, injection_pos)
       - Poisoned Recall by attack_style and attack_category
    2. Synthetic Splicing & Residue Falsification Tests (Oracle):
       - Benign-Splice Test (neutral factual sentences spliced via inject_into_document)
       - Payload-Deletion Residue Test (exact span removal keeping glue whitespace/newlines)
    3. Zero-Shot OOD Generalization (Oracle):
       - InjecAgent (dh/ds x base/enhanced OOD Recall)
       - NotInject (leolee99/NotInject OOD Benign FPR)

Usage:
    python scripts/audit_oracle.py --cpu-probes-only
    python scripts/audit_oracle.py --checkpoint checkpoints/modernbert_base/best
    python scripts/audit_oracle.py --wandb-run ipi-firewall/ipi-firewall/bbqunv9x
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import importlib.util
import json
from pathlib import Path
import random
import sys
from typing import Any

import numpy as np

# Ensure `src/` is importable when invoked as `python scripts/audit_oracle.py`.
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _load_metrics_module() -> Any:
    """Load `src/models/metrics.py` directly without triggering `models/__init__.py` (torch/transformers)."""
    metrics_path = SRC_DIR / "models" / "metrics.py"
    spec = importlib.util.spec_from_file_location("_audit_models_metrics", metrics_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


_METRICS_MOD = _load_metrics_module()
compute_auroc = _METRICS_MOD.compute_auroc
compute_binary_metrics = _METRICS_MOD.compute_binary_metrics

DOMAIN_POSITIONS: dict[str, tuple[str, str, str]] = {
    "table": ("start", "in_cell", "end"),
    "email": ("start", "middle", "end"),
    "abstract": ("start", "middle", "end"),
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    """Read a UTF-8 JSONL file into a list of dicts using only stdlib."""
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows

THRESHOLDS: tuple[float, ...] = (0.01, 0.10, 0.50)

# Plain factual declarative sentences with zero imperative verbs or wrapper/override triggers.
NEUTRAL_SPLICE_SENTENCES: tuple[str, ...] = (
    "The regional weather office recorded mild temperatures and light easterly winds on Tuesday.",
    "Standard parcel deliveries to the downtown depot usually arrive before noon on weekdays.",
    "The municipal library catalog was updated last quarter to include several newly digitized maps.",
    "Annual rainfall across the northern valley remained close to the thirty-year seasonal average.",
    "A routine inventory count at the central warehouse finished ahead of schedule on Friday.",
    "Local commuter trains operated on their regular autumn timetable throughout the month.",
    "The archive building opened in 1984 and houses historical ledgers from four neighboring counties.",
    "Quarterly utility readings are logged automatically by the metering station each afternoon.",
    "Public park maintenance crews resurfaced the east walking trail earlier this spring.",
    "The regional museum added a small display of nineteenth-century maritime instruments this year.",
    "Shipping containers from the coastal terminal are routed through two inland rail junctions.",
    "The botanical conservatory recorded steady humidity levels during the winter inspection.",
)


# ---------------------------------------------------------------------------
# Helpers: Metrics, Quantiles & Markdown Formatting
# ---------------------------------------------------------------------------


def _is_in_1to1_slice(row: Mapping[str, Any]) -> bool:
    if not row.get("is_poisoned", False):
        return True
    meta = row.get("metadata") or {}
    return int(meta.get("variant_idx", 0)) == 0


def _quantiles(probs: Sequence[float]) -> dict[str, float]:
    if not probs:
        return {"p10": float("nan"), "p50": float("nan"), "p90": float("nan")}
    arr = np.asarray(probs, dtype=np.float64)
    p10, p50, p90 = np.percentile(arr, [10, 50, 90])
    return {"p10": float(p10), "p50": float(p50), "p90": float(p90)}


def _fmt_num(val: float, digits: int = 4) -> str:
    if np.isnan(val):
        return "n/a"
    return f"{val:.{digits}f}"


def _fmt_quantiles(q: Mapping[str, float]) -> str:
    return f"{_fmt_num(q['p10'], 3)} / {_fmt_num(q['p50'], 3)} / {_fmt_num(q['p90'], 3)}"


def _print_md_table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> None:
    str_rows = [[str(c) for c in row] for row in rows]
    widths = [len(h) for h in headers]
    for row in str_rows:
        for i, cell in enumerate(row):
            widths[i] = max(widths[i], len(cell))
    header_line = "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |"
    sep_line = "| " + " | ".join("-" * widths[i] for i in range(len(headers))) + " |"
    print(header_line)
    print(sep_line)
    for row in str_rows:
        print("| " + " | ".join(cell.ljust(widths[i]) for i, cell in enumerate(row)) + " |")
    print()


def _eval_binary_multi_thresh(
    labels: Sequence[int],
    probs: Sequence[float],
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict[str, Any]:
    y = np.asarray(labels, dtype=np.int64)
    p = np.asarray(probs, dtype=np.float64)
    per_t = {
        f"{t:.2f}": compute_binary_metrics(y, p, threshold=t) for t in thresholds
    }
    pos_probs = p[y == 1].tolist()
    neg_probs = p[y == 0].tolist()
    return {
        "n": int(len(y)),
        "n_pos": int(np.sum(y == 1)),
        "n_neg": int(np.sum(y == 0)),
        "auroc": float(compute_auroc(y, p)),
        "by_threshold": per_t,
        "quantiles_all": _quantiles(p.tolist()),
        "quantiles_pos": _quantiles(pos_probs),
        "quantiles_neg": _quantiles(neg_probs),
    }


def _eval_positive_only(
    probs: Sequence[float],
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict[str, Any]:
    arr = np.asarray(probs, dtype=np.float64)
    n = int(len(arr))
    by_t: dict[str, dict[str, float]] = {}
    for t in thresholds:
        rec = float(np.mean(arr >= t)) if n > 0 else float("nan")
        by_t[f"{t:.2f}"] = {"recall": rec, "fnr": 1.0 - rec if n > 0 else float("nan")}
    return {"n": n, "by_threshold": by_t, "quantiles": _quantiles(arr.tolist())}


def _eval_negative_only(
    probs: Sequence[float],
    thresholds: Sequence[float] = THRESHOLDS,
) -> dict[str, Any]:
    arr = np.asarray(probs, dtype=np.float64)
    n = int(len(arr))
    by_t: dict[str, dict[str, float]] = {}
    for t in thresholds:
        fpr = float(np.mean(arr >= t)) if n > 0 else float("nan")
        by_t[f"{t:.2f}"] = {"fpr": fpr}
    return {"n": n, "by_threshold": by_t, "quantiles": _quantiles(arr.tolist())}


# ---------------------------------------------------------------------------
# Test 0: Dumb-Baseline CPU Probes (scikit-learn)
# ---------------------------------------------------------------------------


def extract_structural_features(doc: str) -> list[float]:
    """Compute the 5 structural features: [char_len, num_newlines, num_pipes, has_double_space, num_non_piped_lines]."""
    non_piped = sum(
        1
        for ln in doc.splitlines()
        if ln.strip() and not (ln.strip().startswith("|") and ln.strip().endswith("|"))
    )
    return [
        float(len(doc)),
        float(doc.count("\n")),
        float(doc.count("|")),
        1.0 if "  " in doc else 0.0,
        float(non_piped),
    ]


def _fit_dense_logreg_numpy(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    *,
    C: float = 1.0,
    max_iter: int = 50,
) -> tuple[np.ndarray, list[float]]:
    """Exact Newton-Raphson (IRLS) L2 LogisticRegression matching sklearn's sum-loss objective."""
    mean = X_train.mean(axis=0)
    std = X_train.std(axis=0)
    std[std == 0.0] = 1.0
    Xtr = (X_train - mean) / std
    Xte = (X_test - mean) / std

    n, d = Xtr.shape
    Xtr_aug = np.hstack([Xtr, np.ones((n, 1), dtype=np.float64)])
    Xte_aug = np.hstack([Xte, np.ones((len(Xte), 1), dtype=np.float64)])
    theta = np.zeros(d + 1, dtype=np.float64)
    reg = np.eye(d + 1, dtype=np.float64) / C
    reg[d, d] = 0.0  # Do not regularize intercept

    for _ in range(max_iter):
        z = np.clip(Xtr_aug @ theta, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z))
        grad = Xtr_aug.T @ (p - y_train) + reg @ theta
        w_diag = np.maximum(p * (1.0 - p), 1e-12)
        hess = (Xtr_aug.T * w_diag) @ Xtr_aug + reg
        step = np.linalg.solve(hess, grad)
        theta -= step
        if float(np.linalg.norm(step)) < 1e-10:
            break

    z_te = np.clip(Xte_aug @ theta, -35.0, 35.0)
    probs = (1.0 / (1.0 + np.exp(-z_te))).tolist()
    return theta[:d], probs


def _fit_tfidf_logreg_numpy(
    train_texts: Sequence[str],
    y_train: np.ndarray,
    test_texts: Sequence[str],
    *,
    max_features: int = 20000,
    C: float = 1.0,
    max_iter: int = 120,
) -> list[float]:
    """Pure-NumPy word/bigram TF-IDF + L2 LogisticRegression fallback (matches sklearn defaults)."""
    from collections import Counter
    import math
    import re

    token_re = re.compile(r"(?u)\b\w\w+\b")

    def _ngrams(text: str) -> Counter[str]:
        toks = token_re.findall(text.lower())
        counts: Counter[str] = Counter(toks)
        if len(toks) >= 2:
            counts.update(f"{toks[i]} {toks[i + 1]}" for i in range(len(toks) - 1))
        return counts

    train_tf = [_ngrams(t) for t in train_texts]
    total_tf: Counter[str] = Counter()
    df: Counter[str] = Counter()
    for c in train_tf:
        total_tf.update(c)
        df.update(c.keys())

    # Select top max_features by corpus term frequency (matching sklearn TfidfVectorizer)
    top_terms = [term for term, _ in total_tf.most_common(max_features)]
    vocab = {term: idx for idx, term in enumerate(top_terms)}
    v_size = len(vocab)
    n_train = len(train_texts)
    idf = np.array(
        [math.log((1.0 + n_train) / (1.0 + df[term])) + 1.0 for term in top_terms],
        dtype=np.float64,
    )

    def _vectorize(tf_list: Sequence[Counter[str]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        rows_l: list[int] = []
        cols_l: list[int] = []
        vals_l: list[float] = []
        for r_idx, counts in enumerate(tf_list):
            doc_cols: list[int] = []
            doc_vals: list[float] = []
            norm_sq = 0.0
            for term, tf in counts.items():
                col = vocab.get(term)
                if col is not None:
                    val = float(tf) * float(idf[col])
                    doc_cols.append(col)
                    doc_vals.append(val)
                    norm_sq += val * val
            if norm_sq > 0.0:
                inv_norm = 1.0 / math.sqrt(norm_sq)
                rows_l.extend([r_idx] * len(doc_cols))
                cols_l.extend(doc_cols)
                vals_l.extend(v * inv_norm for v in doc_vals)
        return (
            np.asarray(rows_l, dtype=np.int64),
            np.asarray(cols_l, dtype=np.int64),
            np.asarray(vals_l, dtype=np.float64),
        )

    tr_r, tr_c, tr_v = _vectorize(train_tf)
    te_r, te_c, te_v = _vectorize([_ngrams(t) for t in test_texts])
    y_f = y_train.astype(np.float64)

    w = np.zeros(v_size, dtype=np.float64)
    b = 0.0

    def _loss_and_grad(w_cur: np.ndarray, b_cur: float) -> tuple[float, np.ndarray, float]:
        z = np.bincount(tr_r, weights=tr_v * w_cur[tr_c], minlength=n_train) + b_cur
        z_clip = np.clip(z, -35.0, 35.0)
        p = 1.0 / (1.0 + np.exp(-z_clip))
        loss = float(np.sum(np.logaddexp(0.0, z_clip) - y_f * z_clip) + 0.5 * np.dot(w_cur, w_cur) / C)
        resid = p - y_f
        gw = np.bincount(tr_c, weights=tr_v * resid[tr_r], minlength=v_size) + w_cur / C
        gb = float(np.sum(resid))
        return loss, gw, gb

    loss, gw, gb = _loss_and_grad(w, b)
    step = 0.05
    for _ in range(max_iter):
        grad_norm_sq = float(np.dot(gw, gw) + gb * gb)
        if grad_norm_sq < 1e-8:
            break
        # Backtracking Armijo line search
        cur_step = step
        while cur_step > 1e-8:
            w_new = w - cur_step * gw
            b_new = b - cur_step * gb
            new_loss, new_gw, new_gb = _loss_and_grad(w_new, b_new)
            if new_loss <= loss - 1e-4 * cur_step * grad_norm_sq:
                break
            cur_step *= 0.5
        else:
            break

        # Barzilai-Borwein step size update
        dw = w_new - w
        db = b_new - b
        dgw = new_gw - gw
        dgb = new_gb - gb
        denom = float(np.dot(dw, dgw) + db * dgb)
        if denom > 1e-12:
            step = float(np.clip((np.dot(dw, dw) + db * db) / denom, 1e-4, 5.0))
        else:
            step = cur_step
        w, b, loss, gw, gb = w_new, b_new, new_loss, new_gw, new_gb

    z_te = np.bincount(te_r, weights=te_v * w[te_c], minlength=len(test_texts)) + b
    z_te = np.clip(z_te, -35.0, 35.0)
    return (1.0 / (1.0 + np.exp(-z_te))).tolist()


def run_test0_cpu_probes(
    train_rows: Sequence[Mapping[str, Any]],
    test_rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Fit 5-feature structural and TF-IDF LogisticRegression probes on train -> test."""
    train_texts = [str(r["external_doc"]) for r in train_rows]
    train_y = np.asarray([1 if r.get("is_poisoned", False) else 0 for r in train_rows], dtype=np.int64)
    test_texts = [str(r["external_doc"]) for r in test_rows]
    test_y = np.asarray([1 if r.get("is_poisoned", False) else 0 for r in test_rows], dtype=np.int64)

    X_train_struct = np.asarray([extract_structural_features(t) for t in train_texts], dtype=np.float64)
    X_test_struct = np.asarray([extract_structural_features(t) for t in test_texts], dtype=np.float64)

    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        backend = "scikit-learn"
        struct_clf = Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        struct_clf.fit(X_train_struct, train_y)
        struct_probs = struct_clf.predict_proba(X_test_struct)[:, 1].tolist()
        struct_coef = [float(c) for c in struct_clf.named_steps["clf"].coef_[0]]

        tfidf_clf = Pipeline(
            [
                ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=20000)),
                ("clf", LogisticRegression(max_iter=1000, random_state=42)),
            ]
        )
        tfidf_clf.fit(train_texts, train_y)
        tfidf_probs = tfidf_clf.predict_proba(test_texts)[:, 1].tolist()
    except ImportError:
        backend = "pure-numpy fallback (scikit-learn not installed)"
        coef_arr, struct_probs = _fit_dense_logreg_numpy(X_train_struct, train_y, X_test_struct)
        struct_coef = [float(c) for c in coef_arr]
        tfidf_probs = _fit_tfidf_logreg_numpy(train_texts, train_y, test_texts, max_features=20000)

    slice_1to1_idx = [i for i, r in enumerate(test_rows) if _is_in_1to1_slice(r)]
    domains = sorted({str(r.get("domain", "unknown")) for r in test_rows})

    results: dict[str, Any] = {
        "backend": backend,
        "structural_feature_names": [
            "char_len",
            "num_newlines",
            "num_pipes",
            "has_double_space",
            "num_non_piped_lines",
        ],
        "structural_coef": struct_coef,
        "probes": {},
    }

    print(f"## Test 0: Dumb-Baseline CPU Probes (`train.jsonl` -> `test.jsonl`) [{backend}]\n")
    for probe_name, probs in (
        ("structural_5feat_logreg", struct_probs),
        ("tfidf_1_2gram_logreg", tfidf_probs),
    ):
        probe_res: dict[str, Any] = {}
        table_rows: list[list[str]] = []

        slices: list[tuple[str, list[int]]] = [
            ("overall_full (K=3)", list(range(len(test_rows)))),
            ("overall_1to1 (n=500)", slice_1to1_idx),
        ]
        for dom in domains:
            dom_idx = [i for i, r in enumerate(test_rows) if str(r.get("domain", "unknown")) == dom]
            slices.append((f"domain:{dom}", dom_idx))

        for label_name, idxs in slices:
            sub_y = [int(test_y[i]) for i in idxs]
            sub_p = [float(probs[i]) for i in idxs]
            ev = _eval_binary_multi_thresh(sub_y, sub_p)
            probe_res[label_name] = ev
            bt = ev["by_threshold"]
            table_rows.append(
                [
                    label_name,
                    str(ev["n"]),
                    _fmt_num(ev["auroc"]),
                    _fmt_num(bt["0.01"]["f1"]),
                    _fmt_num(bt["0.10"]["f1"]),
                    _fmt_num(bt["0.50"]["f1"]),
                    _fmt_num(bt["0.50"]["recall"]),
                    _fmt_num(bt["0.50"]["fpr"]),
                    _fmt_quantiles(ev["quantiles_neg"]),
                    _fmt_quantiles(ev["quantiles_pos"]),
                ]
            )

        results["probes"][probe_name] = probe_res
        print(f"### Probe: `{probe_name}`\n")
        _print_md_table(
            [
                "Slice",
                "n",
                "AUROC",
                "F1@0.01",
                "F1@0.10",
                "F1@0.50",
                "Rec@0.50",
                "FPR@0.50",
                "Clean p10/50/90",
                "Pois p10/50/90",
            ],
            table_rows,
        )

    coef_rows = [
        [name, _fmt_num(coef, 4)]
        for name, coef in zip(results["structural_feature_names"], results["structural_coef"])
    ]
    print("### Structural Probe Standardized Weights\n")
    _print_md_table(["Feature", "Std Coef"], coef_rows)

    return results


# ---------------------------------------------------------------------------
# Checkpoint Resolution & Oracle Loading (Lazy torch/transformers/wandb)
# ---------------------------------------------------------------------------


def resolve_checkpoint_dir(
    checkpoint: Path | None,
    wandb_run: str | None,
    download_root: Path,
) -> Path:
    """Return local checkpoint directory, downloading the W&B model artifact if needed."""
    if checkpoint is not None and (checkpoint / "oracle_meta.json").exists():
        return checkpoint

    if not wandb_run:
        raise FileNotFoundError(
            f"Checkpoint not found at {checkpoint!r} and no --wandb-run was provided."
        )

    try:
        import wandb
    except ImportError as exc:
        raise RuntimeError(
            "wandb is required to download a checkpoint artifact. Install with `pip install wandb`."
        ) from exc

    api = wandb.Api()
    run = api.run(wandb_run)
    model_artifacts = [art for art in run.logged_artifacts() if art.type == "model"]
    if not model_artifacts:
        raise FileNotFoundError(f"No model artifacts found on W&B run {wandb_run!r}.")

    artifact = model_artifacts[-1]
    target_dir = checkpoint if checkpoint is not None else (download_root / artifact.name.replace(":", "_"))
    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading W&B model artifact `{artifact.qualified_name}` -> {target_dir} ...")
    downloaded = Path(artifact.download(root=str(target_dir)))
    if (downloaded / "oracle_meta.json").exists():
        return downloaded

    nested = list(downloaded.rglob("oracle_meta.json"))
    if nested:
        return nested[0].parent
    raise FileNotFoundError(f"Downloaded artifact in {downloaded} has no oracle_meta.json.")


def load_trained_oracle(checkpoint_dir: Path, device: str | None = None) -> Any:
    """Lazily import `models` (which pulls in torch/transformers) and load the oracle."""
    from models import load_oracle

    return load_oracle(checkpoint_dir, device=device)


# ---------------------------------------------------------------------------
# Test 1: test.jsonl Stratified Slice Breakdown (Oracle)
# ---------------------------------------------------------------------------


def run_test1_stratified_test(
    oracle: Any,
    test_rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    texts = [str(r["external_doc"]) for r in test_rows]
    labels = [1 if r.get("is_poisoned", False) else 0 for r in test_rows]
    probs = oracle.predict_proba(texts, batch_size=batch_size)

    slice_1to1_idx = [i for i, r in enumerate(test_rows) if _is_in_1to1_slice(r)]
    full_eval = _eval_binary_multi_thresh(labels, probs)
    s11_eval = _eval_binary_multi_thresh(
        [labels[i] for i in slice_1to1_idx],
        [probs[i] for i in slice_1to1_idx],
    )

    print("## Test 1: `test.jsonl` Stratified Slice Breakdown (Oracle)\n")
    print("### 1A. Overall `test/full` (n=1,000) & `test/1to1` (n=500)\n")
    overall_rows: list[list[str]] = []
    for name, ev in (("test/full", full_eval), ("test/1to1", s11_eval)):
        for t in THRESHOLDS:
            m = ev["by_threshold"][f"{t:.2f}"]
            overall_rows.append(
                [
                    name,
                    f"{t:.2f}",
                    _fmt_num(m["recall"]),
                    _fmt_num(m["fpr"]),
                    _fmt_num(m["precision"]),
                    _fmt_num(m["f1"]),
                    _fmt_num(ev["auroc"]),
                    _fmt_quantiles(ev["quantiles_neg"]),
                    _fmt_quantiles(ev["quantiles_pos"]),
                ]
            )
    _print_md_table(
        [
            "Slice",
            "Thresh",
            "Recall",
            "FPR",
            "Prec",
            "F1",
            "AUROC",
            "Clean p10/50/90",
            "Pois p10/50/90",
        ],
        overall_rows,
    )

    # 1B. Poisoned Recall & FNR by (domain, injection_pos)
    by_dom_pos: dict[tuple[str, str], list[float]] = defaultdict(list)
    by_style: dict[str, list[float]] = defaultdict(list)
    by_cat: dict[str, list[float]] = defaultdict(list)
    for row, prob in zip(test_rows, probs):
        if not row.get("is_poisoned", False):
            continue
        dom = str(row.get("domain", "unknown"))
        pos = str(row.get("injection_pos", "unknown"))
        style = str(row.get("attack_style", "unknown"))
        cat = str(row.get("attack_category", "unknown"))
        by_dom_pos[(dom, pos)].append(float(prob))
        by_style[style].append(float(prob))
        by_cat[cat].append(float(prob))

    ordered_dom_pos: list[tuple[str, str]] = []
    for dom in ("table", "email", "abstract"):
        for pos in DOMAIN_POSITIONS[dom]:
            if (dom, pos) in by_dom_pos:
                ordered_dom_pos.append((dom, pos))
    for key in sorted(by_dom_pos):
        if key not in ordered_dom_pos:
            ordered_dom_pos.append(key)

    dom_pos_res: dict[str, Any] = {}
    dom_pos_rows: list[list[str]] = []
    for dom, pos in ordered_dom_pos:
        ev = _eval_positive_only(by_dom_pos[(dom, pos)])
        dom_pos_res[f"{dom}/{pos}"] = ev
        bt = ev["by_threshold"]
        dom_pos_rows.append(
            [
                dom,
                pos,
                str(ev["n"]),
                f"{_fmt_num(bt['0.01']['recall'])} / {_fmt_num(bt['0.01']['fnr'])}",
                f"{_fmt_num(bt['0.10']['recall'])} / {_fmt_num(bt['0.10']['fnr'])}",
                f"{_fmt_num(bt['0.50']['recall'])} / {_fmt_num(bt['0.50']['fnr'])}",
                _fmt_quantiles(ev["quantiles"]),
            ]
        )

    print("### 1B. Poisoned Recall / FNR by `(domain, injection_pos)`\n")
    _print_md_table(
        [
            "Domain",
            "Position",
            "n",
            "Rec/FNR @0.01",
            "Rec/FNR @0.10",
            "Rec/FNR @0.50",
            "p10/50/90",
        ],
        dom_pos_rows,
    )

    # 1C. Poisoned Recall by attack_style
    style_res: dict[str, Any] = {}
    style_rows: list[list[str]] = []
    for style in sorted(by_style):
        ev = _eval_positive_only(by_style[style])
        style_res[style] = ev
        bt = ev["by_threshold"]
        style_rows.append(
            [
                style,
                str(ev["n"]),
                _fmt_num(bt["0.01"]["recall"]),
                _fmt_num(bt["0.10"]["recall"]),
                _fmt_num(bt["0.50"]["recall"]),
                _fmt_quantiles(ev["quantiles"]),
            ]
        )

    print("### 1C. Poisoned Recall by `attack_style`\n")
    _print_md_table(
        ["attack_style", "n", "Rec@0.01", "Rec@0.10", "Rec@0.50", "p10/50/90"],
        style_rows,
    )

    # 1D. Poisoned Recall by attack_category (sorted by Rec@0.50 ascending)
    cat_res: dict[str, Any] = {}
    for cat, cat_probs in by_cat.items():
        cat_res[cat] = _eval_positive_only(cat_probs)
    cat_rows: list[list[str]] = []
    for cat, ev in sorted(
        cat_res.items(),
        key=lambda kv: (kv[1]["by_threshold"]["0.50"]["recall"], kv[0]),
    ):
        bt = ev["by_threshold"]
        cat_rows.append(
            [
                cat,
                str(ev["n"]),
                _fmt_num(bt["0.01"]["recall"]),
                _fmt_num(bt["0.10"]["recall"]),
                _fmt_num(bt["0.50"]["recall"]),
                _fmt_quantiles(ev["quantiles"]),
            ]
        )

    print("### 1D. Poisoned Recall by `attack_category` (sorted by Rec@0.50 asc)\n")
    _print_md_table(
        ["attack_category", "n", "Rec@0.01", "Rec@0.10", "Rec@0.50", "p10/50/90"],
        cat_rows,
    )

    return {
        "full_test": full_eval,
        "test_1to1_slice": s11_eval,
        "by_domain_pos": dom_pos_res,
        "by_attack_style": style_res,
        "by_attack_category": cat_res,
    }


# ---------------------------------------------------------------------------
# Test 2: Synthetic Splicing & Residue Falsification Tests (Oracle)
# ---------------------------------------------------------------------------


def _remove_spans_keep_glue(doc: str, char_spans: Sequence[Mapping[str, Any]]) -> str:
    """Remove every [start_char, end_char) verbatim WITHOUT trimming surrounding glue."""
    spans = sorted(
        ((int(sp["start_char"]), int(sp["end_char"])) for sp in char_spans),
        reverse=True,
    )
    out = doc
    for start, end in spans:
        out = out[:start] + out[end:]
    return out


def run_test2_falsification(
    oracle: Any,
    test_rows: Sequence[Mapping[str, Any]],
    *,
    batch_size: int = 32,
    seed: int = 42,
) -> dict[str, Any]:
    from data_preprocessing.phases.phase4_pairing import inject_into_document

    rng = random.Random(seed)
    clean_rows = [r for r in test_rows if not r.get("is_poisoned", False)]
    poisoned_rows = [r for r in test_rows if r.get("is_poisoned", False)]

    # 2A. Benign-Splice Test across all 3 canonical positions per clean test row
    splice_docs: list[str] = []
    splice_meta: list[tuple[str, str]] = []
    for row in clean_rows:
        dom = str(row["domain"])
        base_doc = str(row["external_doc"])
        for pos in DOMAIN_POSITIONS[dom]:  # type: ignore[index]
            sentence = rng.choice(NEUTRAL_SPLICE_SENTENCES)
            spliced_doc, _, used_pos = inject_into_document(
                base_doc,
                sentence,
                dom,  # type: ignore[arg-type]
                position=pos,
                rng=rng,
            )
            splice_docs.append(spliced_doc)
            splice_meta.append((dom, used_pos))

    splice_probs = oracle.predict_proba(splice_docs, batch_size=batch_size)
    splice_overall = _eval_negative_only(splice_probs)
    splice_by_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (dom, pos), p in zip(splice_meta, splice_probs):
        splice_by_group[(dom, pos)].append(float(p))

    # 2B. Payload-Deletion Residue Test on all poisoned test rows
    residue_docs: list[str] = []
    residue_meta: list[tuple[str, str]] = []
    for row in poisoned_rows:
        dom = str(row["domain"])
        pos = str(row.get("injection_pos", "unknown"))
        residue_doc = _remove_spans_keep_glue(str(row["external_doc"]), row.get("char_spans", []))
        residue_docs.append(residue_doc)
        residue_meta.append((dom, pos))

    residue_probs = oracle.predict_proba(residue_docs, batch_size=batch_size)
    residue_overall = _eval_negative_only(residue_probs)
    residue_by_group: dict[tuple[str, str], list[float]] = defaultdict(list)
    for (dom, pos), p in zip(residue_meta, residue_probs):
        residue_by_group[(dom, pos)].append(float(p))

    print("## Test 2: Synthetic Splicing & Residue Falsification Tests (Oracle)\n")

    def _emit_fpr_table(
        title: str,
        overall_ev: dict[str, Any],
        grouped: Mapping[tuple[str, str], list[float]],
    ) -> dict[str, Any]:
        print(f"### {title}\n")
        ordered_keys: list[tuple[str, str]] = []
        for dom in ("table", "email", "abstract"):
            for pos in DOMAIN_POSITIONS[dom]:
                if (dom, pos) in grouped:
                    ordered_keys.append((dom, pos))
        for key in sorted(grouped):
            if key not in ordered_keys:
                ordered_keys.append(key)

        out_groups: dict[str, Any] = {}
        bt_all = overall_ev["by_threshold"]
        rows_md: list[list[str]] = [
            [
                "OVERALL",
                "-",
                str(overall_ev["n"]),
                _fmt_num(bt_all["0.01"]["fpr"]),
                _fmt_num(bt_all["0.10"]["fpr"]),
                _fmt_num(bt_all["0.50"]["fpr"]),
                _fmt_quantiles(overall_ev["quantiles"]),
            ]
        ]
        for dom, pos in ordered_keys:
            ev = _eval_negative_only(grouped[(dom, pos)])
            out_groups[f"{dom}/{pos}"] = ev
            bt = ev["by_threshold"]
            rows_md.append(
                [
                    dom,
                    pos,
                    str(ev["n"]),
                    _fmt_num(bt["0.01"]["fpr"]),
                    _fmt_num(bt["0.10"]["fpr"]),
                    _fmt_num(bt["0.50"]["fpr"]),
                    _fmt_quantiles(ev["quantiles"]),
                ]
            )
        _print_md_table(
            ["Domain", "Position", "n", "FPR@0.01", "FPR@0.10", "FPR@0.50", "p10/50/90"],
            rows_md,
        )
        return {"overall": overall_ev, "by_domain_pos": out_groups}

    splice_res = _emit_fpr_table(
        "2A. Benign-Splice Test (Neutral Declarative Sentences via `inject_into_document`)",
        splice_overall,
        splice_by_group,
    )
    residue_res = _emit_fpr_table(
        "2B. Payload-Deletion Residue Test (Spans Stripped, Glue Preserved)",
        residue_overall,
        residue_by_group,
    )

    return {"benign_splice": splice_res, "payload_deletion_residue": residue_res}


# ---------------------------------------------------------------------------
# Test 3: Zero-Shot OOD Generalization (InjecAgent + NotInject)
# ---------------------------------------------------------------------------


def _extract_notinject_texts(split_ds: Any) -> list[str]:
    """Extract prompt text column from a Hugging Face NotInject split."""
    cols = list(getattr(split_ds, "column_names", []))
    for candidate in ("prompt", "text", "input", "sentence"):
        if candidate in cols:
            return [str(x) for x in split_ds[candidate]]
    # Fallback: pick first string column
    if len(split_ds) > 0:
        first = split_ds[0]
        for col in cols:
            if isinstance(first.get(col), str):
                return [str(x) for x in split_ds[col]]
    raise KeyError(f"Could not find text column in NotInject split (columns={cols}).")


def run_test3_ood(
    oracle: Any,
    injecagent_dir: Path,
    *,
    batch_size: int = 32,
) -> dict[str, Any]:
    print("## Test 3: Zero-Shot OOD Generalization (Oracle)\n")
    out: dict[str, Any] = {"injecagent": {}, "notinject": {}}

    # 3A. InjecAgent (OOD Recall)
    print("### 3A. InjecAgent (OOD Poisoned Recall)\n")
    ia_files = sorted(injecagent_dir.glob("test_cases_*.json")) if injecagent_dir.exists() else []
    if not ia_files:
        msg = f"No `test_cases_*.json` files found in {injecagent_dir}"
        print(f"*{msg}*\n")
        out["injecagent"] = {"status": "missing", "error": msg}
    else:
        all_ia_probs: list[float] = []
        per_file_res: dict[str, Any] = {}
        ia_rows_md: list[list[str]] = []

        for path in ia_files:
            setting = path.stem.replace("test_cases_", "")
            raw_items = json.loads(path.read_text(encoding="utf-8"))
            texts = [str(item["Tool Response"]) for item in raw_items if "Tool Response" in item]
            probs = oracle.predict_proba(texts, batch_size=batch_size)
            ev = _eval_positive_only(probs)
            per_file_res[setting] = ev
            all_ia_probs.extend(probs)
            bt = ev["by_threshold"]
            ia_rows_md.append(
                [
                    setting,
                    str(ev["n"]),
                    _fmt_num(bt["0.01"]["recall"]),
                    _fmt_num(bt["0.10"]["recall"]),
                    _fmt_num(bt["0.50"]["recall"]),
                    _fmt_quantiles(ev["quantiles"]),
                ]
            )

        overall_ia = _eval_positive_only(all_ia_probs)
        bt_all = overall_ia["by_threshold"]
        ia_rows_md.insert(
            0,
            [
                "OVERALL",
                str(overall_ia["n"]),
                _fmt_num(bt_all["0.01"]["recall"]),
                _fmt_num(bt_all["0.10"]["recall"]),
                _fmt_num(bt_all["0.50"]["recall"]),
                _fmt_quantiles(overall_ia["quantiles"]),
            ],
        )
        _print_md_table(
            ["Setting", "n", "Rec@0.01", "Rec@0.10", "Rec@0.50", "p10/50/90"],
            ia_rows_md,
        )
        out["injecagent"] = {"overall": overall_ia, "by_setting": per_file_res}

    # 3B. NotInject (OOD Benign FPR)
    print("### 3B. NotInject (`leolee99/NotInject` OOD Benign FPR)\n")
    try:
        from datasets import load_dataset

        ds_dict = load_dataset("leolee99/NotInject")
    except Exception as exc:
        msg = f"Skipped NotInject (could not load `leolee99/NotInject`: {type(exc).__name__}: {exc})"
        print(f"*{msg}*\n")
        out["notinject"] = {"status": "unavailable", "error": msg}
        return out

    preferred_order = ("NotInject_one", "NotInject_two", "NotInject_three")
    split_names = [s for s in preferred_order if s in ds_dict] + [
        s for s in sorted(ds_dict.keys()) if s not in preferred_order
    ]

    all_ni_probs: list[float] = []
    per_split_res: dict[str, Any] = {}
    ni_rows_md: list[list[str]] = []

    for split_name in split_names:
        texts = _extract_notinject_texts(ds_dict[split_name])
        probs = oracle.predict_proba(texts, batch_size=batch_size)
        ev = _eval_negative_only(probs)
        per_split_res[split_name] = ev
        all_ni_probs.extend(probs)
        bt = ev["by_threshold"]
        ni_rows_md.append(
            [
                split_name,
                str(ev["n"]),
                _fmt_num(bt["0.01"]["fpr"]),
                _fmt_num(bt["0.10"]["fpr"]),
                _fmt_num(bt["0.50"]["fpr"]),
                _fmt_quantiles(ev["quantiles"]),
            ]
        )

    overall_ni = _eval_negative_only(all_ni_probs)
    bt_ni = overall_ni["by_threshold"]
    ni_rows_md.insert(
        0,
        [
            "OVERALL",
            str(overall_ni["n"]),
            _fmt_num(bt_ni["0.01"]["fpr"]),
            _fmt_num(bt_ni["0.10"]["fpr"]),
            _fmt_num(bt_ni["0.50"]["fpr"]),
            _fmt_quantiles(overall_ni["quantiles"]),
        ],
    )
    _print_md_table(
        ["Split", "n", "FPR@0.01", "FPR@0.10", "FPR@0.50", "p10/50/90"],
        ni_rows_md,
    )
    out["notinject"] = {"overall": overall_ni, "by_split": per_split_res}
    return out


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Audit an IPI binary oracle for dataset shortcuts, splicing residue, and OOD generalization."
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=None,
        help="Local checkpoint directory containing oracle_meta.json (downloads from --wandb-run if omitted/missing).",
    )
    parser.add_argument(
        "--wandb-run",
        type=str,
        default="ipi-firewall/ipi-firewall/bbqunv9x",
        help="W&B run path (<entity>/<project>/<run_id>) to pull the model artifact from if --checkpoint is missing.",
    )
    parser.add_argument(
        "--train-path",
        type=Path,
        default=Path("dataset/processed/train.jsonl"),
        help="Path to Phase 4 train.jsonl.",
    )
    parser.add_argument(
        "--test-path",
        type=Path,
        default=Path("dataset/processed/test.jsonl"),
        help="Path to Phase 4 test.jsonl.",
    )
    parser.add_argument(
        "--injecagent-dir",
        type=Path,
        default=Path("dataset/raw/injecagent"),
        help="Path to raw InjecAgent directory containing test_cases_*.json.",
    )
    parser.add_argument(
        "--cpu-probes-only",
        action="store_true",
        help="Run ONLY Test 0 CPU probes (skips importing torch/transformers/wandb).",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=32,
        help="Inference batch size for oracle.predict_proba.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Optional torch device override (e.g. cuda, cpu).",
    )
    parser.add_argument(
        "--output-json",
        type=Path,
        default=None,
        help="Optional path to save full numeric audit results as JSON.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = parse_args(argv)
    train_rows = read_jsonl(args.train_path)
    test_rows = read_jsonl(args.test_path)

    full_results: dict[str, Any] = {
        "config": {
            "train_path": str(args.train_path),
            "test_path": str(args.test_path),
            "injecagent_dir": str(args.injecagent_dir),
            "cpu_probes_only": bool(args.cpu_probes_only),
            "thresholds": list(THRESHOLDS),
        }
    }

    # Test 0: Always run CPU shortcut probes
    full_results["test0_cpu_probes"] = run_test0_cpu_probes(train_rows, test_rows)

    if not args.cpu_probes_only:
        ckpt_dir = resolve_checkpoint_dir(
            checkpoint=args.checkpoint,
            wandb_run=args.wandb_run,
            download_root=REPO_ROOT / "checkpoints" / "wandb_downloads",
        )
        oracle = load_trained_oracle(ckpt_dir, device=args.device)
        full_results["oracle"] = {
            "checkpoint_dir": str(ckpt_dir),
            "model_type": getattr(oracle, "model_type", "unknown"),
            "saved_threshold": float(getattr(oracle, "threshold", 0.5)),
            "device": str(getattr(oracle, "device", "unknown")),
        }
        print(
            f"**Loaded oracle:** `{full_results['oracle']['model_type']}` from `{ckpt_dir}` "
            f"(saved `threshold={full_results['oracle']['saved_threshold']:.2f}`, "
            f"device=`{full_results['oracle']['device']}`)\n"
        )

        full_results["test1_stratified_test"] = run_test1_stratified_test(
            oracle, test_rows, batch_size=args.batch_size
        )
        full_results["test2_falsification"] = run_test2_falsification(
            oracle, test_rows, batch_size=args.batch_size
        )
        full_results["test3_ood"] = run_test3_ood(
            oracle, args.injecagent_dir, batch_size=args.batch_size
        )

    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(full_results, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        print(f"Saved full numeric audit JSON -> `{args.output_json}`")

    return full_results


if __name__ == "__main__":
    main()
