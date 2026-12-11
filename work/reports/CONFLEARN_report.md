# CONFLEARN — OOF confident learning on the frozen ensemble + nested cleaning evaluation

**Task** `task_e7e7722d201c` · **Dispatch** `ctx_bd09dc419455` · **Spec** `work/specs/CONFLEARN_spec.md`
**Seed** `20261210` · **Labels** TRAIN-only targets/evaluation (**W-CL-1**) · **Cleaning** TRAIN targets only
**Submission** unchanged (cleaned artifacts are Section 5 inputs, not a submission change)

Status: **succeeded** — cleaning helps, decisively and honestly measured.

---

## 1. Headline

| question | answer |
|---|---|
| CL noise estimate (full train, frozen ensemble OOF) | confident joint off-diagonal **12,156 / 25,000 (48.6%)**; top conflicts cargo_transit↔tanker_transit (1,565 + 1,434), purse_seining→longlining (801) — consistent with C3's pooled off-diagonal upper bound 0.547 |
| nested baseline (no cleaning) | OOF macro-F1 **0.3379** (byte-faithful to the frozen parquet, max diff 5.0e-9) |
| **nested soft_conflict (chosen)** | **OOF macro-F1 0.3698** (top-1 0.5210) — **Δ = +0.03206, CI [+0.02666, +0.03751], p(Δ>0) = 1.000** (paired ship-level bootstrap, 1,000, seed 20261210) |
| nested hard_delete (screen, LGBM-A) | 0.3592 vs 0.3294 (+0.02990 CI [+0.02418, +0.03600], p = 1.0) — works, slightly below soft_conflict |
| nested soft_quality (screen) | 0.3163 (−0.01292, CI below 0) — **rejected** (global downweighting hurts) |
| rare-class protection | identity_swap (78) and rescue_assist (97) — the only classes < 150 — flagged for diagnostics only: **never deleted, never downweighted**, in every fold's plan (asserted) |
| recommendation | **Adopt the soft_conflict cleaned labels/weights for Section 5** (nested +0.032 macro-F1 with the CI far from 0); the cleaned per-row weights and the cleaned ensemble retrain's test probabilities are saved for the Section 5 A/B. The current submission is NOT changed here |

The gain is large and stable across all five folds (confirm stage, macro-F1: baseline
0.3384 / 0.3452 / 0.3464 / 0.3221 / 0.3330 vs soft_conflict 0.3672 / 0.3832 / 0.3783 / 0.3609 /
0.3554). No single fold carries the result.

---

## 2. Method (Cleanlab-style confident learning, implemented on OOF probabilities)

On the frozen soft-vote ensemble OOF probabilities (`work/reports/ensemble_oof_probs.parquet`,
md5 `d8c18c08…`):

1. **Per-class self-confidence thresholds** `t[j] = mean P[i, j]` over rows labelled j
   (e.g. purse_seining 0.681, trawling 0.495, at_anchor 0.489, going_dark 0.231).
2. **Confident joint** `C[given, confident]`: for each row, the confident class is the argmax
   among classes whose probability meets its threshold; the joint counts confident-agreements on
   the diagonal and conflicts off it. Rows with no class meeting its threshold contribute nothing.
3. **Class-conditional noise rates** = off-diagonal row share of the joint (diagnostic; see the
   caveat below). Per-sample **label quality** `q_i = P[i, y_i]` (self-confidence; median 0.375).
4. **Likely-mislabel table**: given vs confident class with probabilities, per ship
   (`conflearn_likely_mislabels.csv`; train-only, diagnostic — **never a feature, never test
   hand-labelling**).

**Noise-rate caveat (diagnostic-only, stated plainly):** the rate is conditional on the row having
a confident class at all, and for rare classes the model barely predicts them, so their rates
(identity_swap 0.92, rescue_assist 0.87) mostly measure "the model almost never says this", not
that 92% of the labels are wrong. C3's independent harness put the pooled mislabel upper bound at
0.547 (model-error dominated). The cleaning variants do not depend on these rates — they use the
per-row flags and q directly.

---

## 3. Rare-class protection and caps (spec requirements, asserted)

| rule | implementation | evidence |
|---|---|---|
| no deletion of identity_swap / rescue_assist / any class < 150 | both named classes are the only ones < 150; `protected` mask excludes them from deletion AND from downweighting in every fold's plan | `[PASS] protected classes = identity_swap + rescue_assist exactly`; `[PASS] no protected row is deleted` |
| deletion cap ≤ 15% per class | most-confident conflicts first (largest `P[confident] − P[given]` margin), capped per given class | `[PASS] per-class deletion cap respected`; full-train plan deletes 3,716 rows = **14.9%** of train (at_anchor 425, cargo_transit 666, tanker_transit 519, trawling 519, longlining 312, …) |
| flagged but untouched | 175 protected rows flagged for diagnostics only | `conflearn_likely_mislabels.csv` |

---

## 4. Nested evaluation protocol (E2, the critical part)

For each outer C1 fold k (5-fold C1 primary, unchanged):

1. **CL estimation pool = folds ≠ k ONLY** (20,000 rows): thresholds, confident joint, flags and
   weights are computed from those rows' frozen ensemble OOF probabilities + labels. Fold k's rows
   and labels never enter its own cleaning plan.
2. **Clean the training folds** (folds ≠ k) per the variant: delete flagged rows (hard), or
   multiply the class-balanced training weights by the per-row soft weight (soft).
3. **Retrain the same recipe** — LGBM-A for the variant screen, the full 3-member soft-vote
   ensemble (lgb_a + lgb_b + xgb, exact baseline hyperparameters, SEED=20261210) for the confirm
   stage — and predict fold k.
4. **Evaluate on fold k's ORIGINAL labels.** Standard OOF macro-F1 is the only selection
   criterion; the clean-subset metric is diagnostic.

The baseline variant is re-derived inside the same loop and **reproduces the frozen ensemble
parquet bit-faithfully** (max prob diff 5.0e-9 = the parquets' 8-decimal rounding), so the
comparison is exactly against the committed Section 5 base.

**Variants** (per-row weight under the full-train plan; the nested plans are the fold-wise
equivalents):

| variant | rule | deleted | downweighted |
|---|---|---:|---:|
| V0 baseline | no cleaning | 0 | 0 |
| V1 hard_delete | flagged non-protected rows removed (≤ 15% per class) | ~2,970/fold | 0 |
| V2 **soft_conflict** (chosen) | flagged non-protected rows weighted by `q_i`, everyone else 1.0 | 0 | ~9,600/fold |
| V3 soft_quality | all non-protected rows weighted by `q_i` (floor 0.05) | 0 | ~19,860/fold |

---

## 5. Results

### 5.1 Screen (LGBM-A recipe, nested)

| variant | OOF macro-F1 | top-1 | Δ vs baseline (bootstrap CI, p>0) |
|---|---:|---:|---|
| soft_conflict | **0.3624** | 0.5128 | +0.03313 [+0.02642, +0.03966], p = 1.000 |
| hard_delete | 0.3592 | 0.5049 | +0.02990 [+0.02418, +0.03600], p = 1.000 |
| baseline | 0.3294 | 0.4659 | — |
| soft_quality | 0.3163 | 0.4526 | −0.01292 [−0.02120, −0.00500], p = 0.002 → **rejected** |

### 5.2 Confirm (full 3-member soft-vote ensemble, nested)

| variant | OOF macro-F1 | top-1 | Δ vs baseline (bootstrap CI, p>0) |
|---|---:|---:|---|
| **soft_conflict** | **0.3698** | 0.5210 | **+0.03206 [+0.02666, +0.03751], p = 1.000** |
| baseline | 0.3379 | 0.4773 | — |

**Chosen: soft_conflict** (highest nested OOF macro-F1; hard_delete was close but slightly below
at both stages, and soft deletion keeps all training rows — the gentler, better variant).

### 5.3 Per-class F1 deltas (confirm, original labels)

Largest gains: longlining **+0.077**, tanker_transit **+0.062**, at_anchor **+0.054**,
cargo_transit +0.044, going_dark +0.045, unlicensed_fishing +0.045, research_survey +0.048,
catch_transshipment +0.042, drifting_breakdown +0.035, rendezvous_wait +0.031. Rare/protected
classes: identity_swap −0.0006 (flat — protected rows untouched), **rescue_assist −0.0151**
(F1 0.164 → 0.149; small in absolute terms and within label noise, but reported honestly: the
protected class does not benefit from cleaning the rest). Full table:
`work/reports/conflearn_per_class.csv`.

### 5.4 Clean-subset diagnostic (never used for selection)

Fixed mask from the frozen members' agreement (≥ 2 of 3 agree with the label) and p ≥ 0.7:
3,400 ships (13.6%). Baseline nested ensemble macro-F1 on it is 1.0000 by construction; the
cleaned model scores 0.9364 there — i.e. cleaning deliberately perturbs the model's own
confident agreements, which is the point (it trades a little certainty on already-correct rows
for much better behaviour everywhere else). Diagnostic only.

---

## 6. Recommendation for Section 5

1. **Adopt soft_conflict cleaning for Section 5's training labels/weights.** Nested OOF macro-F1
   improves +0.032 (0.3379 → 0.3698) with the paired-bootstrap CI far from zero and uniform
   per-fold gains. The per-row weights are in `conflearn_cleaned_labels.csv`
   (`soft_weight`; protected rows weight 1.0).
2. **A/B, not a submission change:** the cleaned ensemble retrain's test probabilities are saved
   (`work/reports/conflearn_test_probs.parquet`, 15,000×20, gitignored, regenerable) so Section 5
   can compare cleaned vs frozen bases on its own nested criteria. The current submission is
   untouched by this task.
3. **Keep hard_delete as the fallback** if Section 5 prefers explicit row removal (screen Δ
   +0.030, similar behaviour, slightly below soft_conflict).
4. **Do not** use soft_quality (rejected), the CL noise rates as features, or the likely-mislabel
   table for anything other than diagnostics; identity_swap/rescue_assist labels stay exactly as
   they are.

---

## 7. Determinism

Two consecutive full runs of `conflearn.py` (~9.5 min each) produce **byte-identical** artifacts
(md5-verified across runs): the diagnostics, likely-mislabel and cleaned-labels CSVs, the variant/
per-class/fold/bootstrap metrics, the cleaning stats, the nested OOF parquet, the cleaned-retrain
test parquet, and the deterministic log. Mechanism: deterministic member training (baseline
settings, SEED=20261210), fixed fold order, `mergesort` ordering, deterministic Python loops for
the confident joint. Wall-clock seconds are printed to the console only and excluded from the log.

---

## 8. Artifacts and tracking

| path | content | tracking |
|---|---|---|
| `work/scripts/conflearn.py` | the pipeline | **tracked** |
| `work/reports/conflearn_diagnostics.csv` | full confident joint (18×18 long form) | **tracked** |
| `work/reports/conflearn_likely_mislabels.csv` | per-ship given/confident/probabilities/flags (25,000) | **tracked** (W-CL-1) |
| `work/reports/conflearn_cleaned_labels.csv` | Section 5 consumable: original label, flag, q, protection, soft_weight (25,000) | **tracked** (W-CL-1) |
| `work/reports/conflearn_cleaning_stats.csv` | per-fold deletion/downweight counts | **tracked** |
| `work/reports/conflearn_variants.csv` / `conflearn_per_class.csv` / `conflearn_fold_metrics.csv` / `conflearn_bootstrap.csv` | nested metrics | **tracked** |
| `work/reports/conflearn_oof_probs.parquet` (25,000×22) / `conflearn_test_probs.parquet` (15,000×20) | chosen-variant nested OOF + cleaned retrain test probs | gitignored, regenerable |
| `work/reports/conflearn_output.txt` | deterministic log | **tracked** |

Data files untouched; no submission change; the likely-mislabel table is train-only and is never
imported as a feature nor used to hand-label test ships.

---

## 9. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of | **inherited** | consumes committed feature artifacts and OOF probabilities; no new side-table join |
| **E2** nested cross-fitting | **respected, centrally** | fold k's cleaner/flags/weights are estimated from folds ≠ k only; training folds are cleaned accordingly; evaluation on fold k's ORIGINAL labels; the only whole-train artifacts are the disclosed final cleaned plan/weights and the cleaned retrain, never used for selection |
| **E3** pair-label discipline | **n/a / respected** | no partner label anywhere; C1 fold grouping untouched; the cleaner operates on ship-level rows |
| **E4** reproducibility | **honoured** | two-run byte-identical, deterministic log, script committed |
| **E5** Kaggle privacy | **n/a / honoured** | no token, no upload, no external data |
| **E6/E7** sentinels/duplicates | **inherited** | no new ping-level computation |
| **E8** weights/thresholds | **respected** | class-balanced weights preserved; cleaning multiplies per-row weights (never class priors); no label smoothing; rare classes protected from deletion AND downweighting; soft_quality (the variant that came closest to flattening rare classes) is rejected on OOF evidence |
| **E9** sample_submission/LB | **honoured** | never read; no submission change |
| **E10** audit | **this table** | label analysis is exactly the TRAIN-only target/evaluation the spec authorises (W-CL-1); the likely-mislabel table creates no new feature; the baseline re-derivation is a disclosed reproducibility check (E10 W4) |

**W-CL-1 (standing waiver):** `train_labels.csv` is read only as the supervised target and the
evaluation reference for TRAIN ships. Cleaning modifies TRAIN TARGETS/WEIGHTS only; the
cleaned-labels and likely-mislabel artifacts are diagnostics that never become features and never
touch test/unlabelled ships.
