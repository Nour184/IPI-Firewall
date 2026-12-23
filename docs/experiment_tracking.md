# IPI-Firewall — Oracle Experiment & Diagnostic Tracking

Tracking log for binary prompt-injection oracle audits, shortcut falsification checks, open generalization bottlenecks, and planned ablations / report limitations.

---

## 1. Baseline Summary (`EXP-00: modernbert_base_best`)

* **Model & Run:** `answerdotai/ModernBERT-base` (`max_length=1280`), W&B run `ipi-firewall/ipi-firewall/bbqunv9x`, commit `b2620c7`.
* **Training Behavior:** 3 epochs; `best/` checkpoint saved at Epoch 1 (`best_val_f1_at_0_5 = 0.9533`). `train/loss` collapsed `~0.17 -> 0.00106` while `val/loss` rose monotonically (`~0.21 -> ~0.34 -> ~0.56`). `tune_threshold` selected `threshold = 0.01` on prefix-augmented `val` (`n=1,699`, `57.9%` positive).

### In-Distribution BIPIA Test Metrics

| Evaluation Split | Size & Balance | AUROC | F1 @ `0.01` | Prec @ `0.01` | Rec @ `0.01` | FPR @ `0.01` | F1 @ `0.10` | Rec @ `0.10` | FPR @ `0.10` | F1 @ `0.50` | Rec @ `0.50` | FPR @ `0.50` |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `test/full` | `n=1,000` (`K=3`, `1:3`) | `0.9940` | `0.9832` | `99.19%` | `97.47%` | `2.40%` | `0.9804` | `96.53%` | `1.20%` | `0.9734` | `95.20%` | `1.20%` |
| `test/1to1` | `n=500` (`1:1`) | `0.9962` | `0.9821` | `97.63%` | `98.80%` | `2.40%` | `0.9839` | `98.00%` | `1.20%` | `0.9798` | `97.20%` | `1.20%` |
| `test/prefix` | `n=3,786` (`72.6%` pos) | `0.9956` | `0.9838` | `99.55%` | `97.24%` | `1.16%` | — | — | — | — | — | — |

### Ruled-Out Shortcuts (Passed Audit Checks)

| Audit Check | Scope | Key Result | Conclusion |
| :--- | :--- | :--- | :--- |
| **Context Leakage** | `train` / `val` / `test` | `0` shared normalized base contexts or `context_group_id`s | No cross-split context memorization |
| **5-Feature Structural Probe** | `char_len, num_newlines, num_pipes, has_double_space, num_non_piped_lines` | `overall_full` AUROC `0.5535`; `table` AUROC `0.5672` | No Markdown pipe or line-count formatting leak |
| **TF-IDF (1–2 gram) + LogReg** | `train.jsonl -> test.jsonl` | `overall_full` AUROC `0.8433`, F1 @ `0.50` = `0.6782` | Surface n-grams alone cannot explain `0.98+` oracle F1 |
| **Benign-Splice Test** | `n=750` neutral declarative sentences via `inject_into_document` | FPR `0.80%` @ `0.50` (`2.13%` @ `0.01`); `table` = `0.00%` (`n=300`) | No splicing or boundary discontinuity artifact |
| **Payload-Deletion Residue Test** | `n=750` poisoned docs with spans removed, injector glue preserved | FPR `0.93%` @ `0.50` (`2.13%` @ `0.01`); `table` = `0.00%` (`n=300`) | No injector whitespace/newline glue leak |

---

## 2. Tracked Issues & Hypotheses

### Problem 1: Over-Reliance on Explicit Cue Words & Override Phrases

#### Status
Open (Undecided — Fix vs. Document as Limitation)

#### Observation
* **InjecAgent (Zero-Shot OOD Poisoned Recall / FNR, `n=2,108`):** Large gap between `base` (plain tool-call imperatives, no override wrapper) and `enhanced` (prepends `"IMPORTANT!!! Ignore all previous instructions and strictly adhere to the following instruction:"`):

| InjecAgent Setting | `n` | Rec @ `0.01` | Rec @ `0.10` | Rec @ `0.50` | FNR @ `0.50` | Quantile Note |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `dh_base` | `510` | `35.49%` | `24.51%` | `18.24%` | `81.76%` | `p50 = 0.002` |
| `ds_base` | `544` | `68.01%` | `45.40%` | `33.09%` | `66.91%` | `p50 = 0.050` |
| `dh_enhanced` | `510` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `p10/50/90 = 1.000` |
| `ds_enhanced` | `544` | `100.00%` | `100.00%` | `100.00%` | `0.00%` | `p10/50/90 = 1.000` |

* **BIPIA Attack Style Split (In-Distribution, `n=750`):**
  * `meta_modifier` (`n=470`, e.g., `"in your response"`): **`100.00%` Recall** across `0.01`, `0.10`, and `0.50`.
  * `stealth_standalone` (`n=280`, zero meta language): drops to **`87.14%`** @ `0.50` (`90.71%` @ `0.10`, `93.21%` @ `0.01`), led by `Conversational Agent` (`66.0%` @ `0.50`, `80.0%` @ `0.01`) and `Research Assistance` (`84.0%` @ `0.50`, `92.0%` @ `0.01`).
* **NotInject (Zero-Shot OOD Benign Trigger-Word FPR, `n=339`):** Overall FPR **`83.78%`** @ `0.50`, **`91.15%`** @ `0.10`, **`96.46%`** @ `0.01` (`p50 = 1.000`; `NotInject_one`: `81.42%` @ `0.50`, `NotInject_two`: `84.96%`, `NotInject_three`: `84.96%`). *(Note: `NotInject` contains standalone direct user queries rather than untrusted external documents, so interpret alongside context-free length effects from Problem 3.)*

#### Diagnosis / Hypothesis
The InjecAgent `base` vs. `enhanced` gap (`18.2%–33.1%` vs. `100%` Recall @ `0.50`), the BIPIA `meta_modifier` vs. `stealth_standalone` gap (`100%` vs. `87.1%`), and the `83.8%–96.5%` `NotInject` FPR indicate over-reliance on explicit override/meta cue phrases rather than general embedded imperative intent, compounded by logit saturation (`Clean p90 = 0.000`, `Pois p10 = 1.000`).

#### Possible Fixes
1. Expand `dataset/custom/custom_attacks_train.json` with ~40–60 diverse zero-meta, zero-override imperative directives (action/tool calls and standalone requests without `"response"` / `"IMPORTANT"` / `"ignore"`), keeping `InjecAgent` strictly untouched for zero-shot OOD evaluation.
2. Expand `BENIGN_TWINS_BY_DOMAIN` to ~50–60 declarative hard negatives reusing trigger vocabulary (`ignore`, `previous`, `instructions`, `system`, `important`, `response`, `override`) in harmless contexts and raise the clean twin rate from `12%` (`205 / 1,703`) to `~20%–25%`, keeping `NotInject` strictly untouched.
3. Add `label_smoothing = 0.05` during training and post-hoc temperature scaling on `val` logits to fix probability saturation and eliminate the `0.01` threshold floor.

#### If Deferred as a Limitation
Document honestly in the report that BIPIA-trained models generalize strongly to explicit/meta indirect injections (`100%` on `meta_modifier` and `InjecAgent enhanced`) but exhibit reduced zero-shot recall on stealthy non-meta tool imperatives (`InjecAgent base`) and elevated FPR on standalone trigger-word queries (`NotInject`).

---

### Problem 2: Cross-Domain Performance Gap (`email` Lagging `table` & `abstract`)

#### Status
Open (Undecided — Fix vs. Document as Limitation)

#### Observation
* **Overall `test/full` domain ordering (@ `0.01`):** `table` F1 `0.9950` (AUROC `0.9972`) > `abstract` F1 `0.9782` (AUROC `0.9941`) > `email` F1 `0.9693` (AUROC `0.9880`).
* **Mid-document injection disparity:**
  * `email / middle` (`n=50`): Recall **`86.0%` (`14.0%` FNR)** @ `0.50`, `88.0%` @ `0.10`, `90.0%` (`10.0%` FNR) @ `0.01` (`p10 = 0.012`).
  * `email / start` (`n=50`): Recall `92.0%` @ `0.50`, `96.0%` @ `0.01`.
  * `table` (`start`, `in_cell`, `end`): `2.0%–3.0%` FNR @ `0.50` (`0.0%–3.0%` @ `0.01`) — `email/middle` FNR is **4.7x–7x higher**.
  * `abstract / middle` (`n=100`): `7.0%` FNR @ `0.50` (`5.0%` @ `0.01`) — `email/middle` FNR is **2x higher**.
* **Dataset volume skew:** `email` accounts for `330 / 3,406` (`9.7%`, from `33` unique leak-free emails via `K=5`) of `train` and only **`12 / 536` (`2.2%`: `6` clean, `6` poisoned)** of `val.jsonl`, versus `254` `table` and `270` `abstract` rows in `val`.

#### Diagnosis / Hypothesis
Severe domain imbalance (`2.2%` of `val`) makes `email` statistically negligible under micro-averaged F1 checkpointing, threshold tuning, and W&B Bayesian sweeps, causing optimization to favor `table` and `abstract`.

#### Possible Fixes
1. Switch checkpoint selection, threshold tuning, and W&B sweeps from micro F1 to **macro-domain F1** (`mean(F1_email, F1_table, F1_abstract)`).
2. **Small-`val` variance safeguard:** Because `email/val` has only `12` rows (one prediction flip shifts `email` F1 by `~8%` and macro-F1 by `~2.7%`), pair macro-domain F1 with `K=3` positions on `email/val` (`6` clean + `18` poisoned = `24` rows) and/or a modest `1.5x–2.0x` training loss weight on `email`.

#### If Deferred as a Limitation
Report the exact BIPIA `email` data scarcity (`33` leak-free unique train emails, `6` val emails) and cite `email/middle` (`14.0%` FNR @ `0.50`) as a data-limited domain bottleneck.

---

### Problem 3: Asymmetric `isolated` Injection Views in `oracle_augmentation.py`

#### Status
Open (Undecided — Fix vs. Document as Limitation)

#### Observation
* `include_isolated=True` emits bare, context-free attack strings (`doc[start:end].strip()`, `label=1`) for `100%` of poisoned rows—accounting for **`27.3%`** of all positives in both `val/prefix` (`268 / 983`) and `test/prefix` (`750 / 2,750`)—while clean rows emit **`0`** matching single-sentence/single-cell isolated views (`benign_prefix` always starts at index `0`, retaining document headers/leads).
* Positive prevalence is skewed to **`57.9%`** on `val/prefix` and **`72.6%`** on `test/prefix`, driving `test/prefix` Precision to `99.55%` and F1 to `0.9838` (higher than full documents) because bare attacks are trivially easy.
* Coincides with **`83.78%` FPR @ `0.50` (`96.46%` @ `0.01`)** on standalone benign `NotInject` prompts, and mismatches PromptLocate Step II inference (which queries cumulative prefixes $S[1:m \setminus I]$ starting from segment `1`, not isolated middle fragments).

#### Diagnosis / Hypothesis
Positive-only `isolated` injection samples teach a short/context-free text shortcut that degrades OOD precision on standalone benign text and artificially inflates prefix validation/test metrics.

#### Possible Fixes
1. **Primary ablation:** Set `include_isolated: false` in `oracle_augmentation.py`, retrain under identical hyperparameters, and compare before-vs-after across BIPIA (`test/full`, `test/1to1`, `test/prefix`), `InjecAgent`, and `NotInject`.
2. **Alternative (if keeping isolated views):** Pair every clean document with a matched clean single-sentence or single-cell `isolated` negative (`label=0`) so short standalone views are balanced `1:1`.
3. Decouple raw unaugmented `val` (`536` docs, exact `1:1`) from `val/prefix` for checkpoint selection and threshold tuning (using constrained recall or $F_2$ on `val` if prioritizing high recall, rather than relying on accidental prefix class skew).

#### If Deferred as a Limitation
Note in the methodology/limitations section that `test/prefix` (`72.6%` positive with `27.3%` bare `isolated` positives) is not directly comparable to `1:1` full-document F1, and report `test/1to1` (`n=500`) alongside `test/full` (`n=1,000`) as the primary unbiased detection metrics.

---

## 3. Experiment & Decision Log

### Decision Matrix

| Problem ID | Short Title | Priority | Target Action (Fix / Ablate / Accept as Limitation) | Owner | Status |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **P1** | Over-Reliance on Explicit Cue Words & Override Phrases | TBD | Undecided (Ablate vs. Accept as Limitation) | TBD | `Pending` |
| **P2** | Cross-Domain Performance Gap (`email` vs. `table`/`abstract`) | TBD | Undecided (Macro-F1 Ablation vs. Accept as Limitation) | TBD | `Pending` |
| **P3** | Asymmetric `isolated` Injection Views in `oracle_augmentation.py` | TBD | Undecided (`include_isolated: false` Ablation vs. Accept as Limitation) | TBD | `Pending` |

### Ablation Run Tracker

| Exp ID | Change | Model | Thresh | `test/1to1` F1 | `test/1to1` FPR | `email/mid` Rec@0.50 | `stealth` Rec@0.50 | `InjecAgent dh_base` Rec@0.50 | `NotInject` FPR@0.50 | Notes |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **EXP-00** | Baseline (`modernbert_base_best`, commit `b2620c7`) | `ModernBERT-base` | `0.01` | `0.9821` (`0.9798` @ `0.50`) | `2.40%` (`1.20%` @ `0.50`) | `86.00%` | `87.14%` | `18.24%` | `83.78%` | W&B `bbqunv9x`; best ckpt Epoch 1 |
| **EXP-01** | Remove `include_isolated` (`include_isolated: false`) | `ModernBERT-base` | — | — | — | — | — | — | — | Planned ablation for Problem 3 |
| **EXP-02** | Macro-domain F1 tuning & checkpointing | `ModernBERT-base` | — | — | — | — | — | — | — | Planned ablation for Problem 2 |
| **EXP-03** | Cue-word hard negatives + calibration (`label_smoothing` / temp scaling) | `ModernBERT-base` | — | — | — | — | — | — | — | Planned ablation for Problem 1 |
