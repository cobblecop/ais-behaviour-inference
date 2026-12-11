# ENSEMBLE — consolidate the 3-member ensemble and test edge-score fusion

**Task** `task_e4e7fc224167`-successor · **Spec** `work/specs/ENSEMBLE_spec.md` · **Seed** `20261210`
**Labels** TRAIN-only targets/evaluation · **Edge scores** PAIRWISE model predictions, never labels
**Submission** unchanged (this task freezes the Section 5 base; no threshold tuning here)

Status: **succeeded** — the soft-vote mean is confirmed as the ensemble; edge-score fusion via a
logistic stacker is **not adopted** (honest negative with a useful nuance).

---

## 1. Headline

| question | answer |
|---|---|
| references confirmed? | **yes, exactly** — re-derived LGBM-A OOF macro-F1 **0.3294**, soft-vote **0.3379**; probability-level match to the committed parquets at **max diff 5.0e-9** (their 8-decimal rounding) |
| best combination | **soft-vote mean: OOF macro-F1 0.3379, top-1 0.4773** (nested_weighted 0.3368, logit_mean 0.3364, rank_mean 0.2717) |
| ensemble vs LGBM-A | paired ship-level bootstrap (1,000, seed 20261210): **Δ = +0.00853, CI [+0.00380, +0.01327], p(Δ>0) = 1.000** — the ensemble is genuinely better |
| edge-score fusion | **not adopted.** The logistic stacker vehicle itself loses −0.0331 macro-F1 vs soft-vote *even with no edge features*; within that vehicle the FT/CT edge scores add only +0.0025 macro (CT per-class +0.020). The edge signal is real but the vehicle is inferior — ship the scores to Section 5 as direct features (the PAIRWISE recommendation), not through this stacker |
| frozen artifact | `work/reports/ensemble_oof_probs.parquet` (25,000×22) + `ensemble_test_probs.parquet` (15,000×20), method `soft_mean` — **byte-identical (same md5) to the committed baseline ensemble parquets** |

---

## 2. Members and references (re-derived, not trusted)

The three members are re-derived with the EXACT baseline recipe (same FE1 assembly — 53 KEEP +
55 RELATIVISE through `fold_relativise` — same C1 primary folds, same hyperparameters, same
SEED=20261210; DROP and Group 8 excluded, asserted):

| member | config | role |
|---|---|---|
| `lgb_a` | LightGBM leaves 15, lr 0.10, ff 0.8, subsample 0.9, min_child 20, max_bin 255 | reference single member |
| `lgb_b` | LightGBM leaves 31, lr 0.07, ff 0.6, subsample 0.7, min_child 40, max_bin 63 | diversity member |
| `xgb` | XGBoost 200 × depth 4, hist | diversity member |

Committed references (paths + md5, verified before use):

| artifact | md5 | content |
|---|---|---|
| `work/reports/baseline_oof_probs.parquet` | `d8c18c0871b1757543e84cfae7fb0f25` | committed 3-member ensemble OOF (0.3379) |
| `work/reports/baseline_test_probs.parquet` | `b777de0cf92384bfbfac412789304349` | committed ensemble test probs |
| `work/reports/g6_oof_probs_a.parquet` | `11fd47bcfbe2a81eacc82bc0d8b5159c` | committed LGBM-A FE1-only OOF (0.3294) |
| `work/features/pairwise_ship_scores.parquet` | `282af2adf591f1e2af7b094c9dcd165c` | PAIRWISE per-ship detector scores |

Verification: `max |soft-vote OOF − baseline_oof_probs| = 5.0e-9` and
`max |LGBM-A OOF − g6_oof_probs_a| = 5.0e-9` — i.e. the re-derivation is bit-faithful modulo the
committed parquets' 8-decimal rounding. The target vector and fold assignment match exactly.

---

## 3. Combination evaluation (C1 folds)

| combination | OOF macro-F1 | top-1 | paired bootstrap vs LGBM-A (Δ, CI, p>0) |
|---|---:|---:|---|
| **soft_mean** (mean probabilities) | **0.3379** | 0.4773 | **+0.00853 [+0.00380, +0.01327], p = 1.000** |
| nested_weighted (0.05-simplex grid, inner folds only) | 0.3368 | 0.4786 | +0.00744 [+0.00263, +0.01196], p = 0.999 |
| logit_mean | 0.3364 | 0.4773 | +0.00700 [+0.00175, +0.01195], p = 0.993 |
| lgb_a_single (reference) | 0.3294 | 0.4659 | — |
| rank_mean | 0.2717 | 0.3192 | −0.05735 [−0.06554, −0.04938], p = 0.000 |

**Nested weighted** details: weights fitted per outer fold on the OTHER folds' OOF only (never the
whole OOF); inner-fit weights are stable (k1–k3 = 0.15/0.50/0.35, k0/k4 = 0.40/0.45/0.15); the
frozen final weights would be 0.15/0.50/0.35 (macro-F1 0.3399 in-sample on the whole OOF — reported
for transparency, never used for selection). It does not beat soft_mean out-of-fold.

**rank_mean fails** (−0.057 vs LGBM-A): percentile-ranking flattens the members' calibration and
destroys rare-class ordering (rendezvous_wait gains +0.086 F1 but at_anchor, tanker_transit,
purse_seining, sanctions_tanker collapse) — a textbook over-correction, rejected.

**Chosen: soft_mean.** Robustness rule (disclosed in the script): pick the best simple
combination; switch to a stacker only if it beats the best simple combo by ≥ +0.002 OOF macro-F1
AND its paired bootstrap vs LGBM-A excludes 0. No stacker qualifies (all are below soft_mean).

Per-fold macro-F1 for soft_mean: 0.3384 / 0.3452 / 0.3464 / 0.3221 / 0.3330 (folds 0–4) — no fold
carries the gain alone. Per-class F1 vs LGBM-A (soft_mean): the largest gains are rescue_assist
+0.033, mpa_fishing +0.015, unlicensed_fishing +0.025, sanctions_tanker +0.015, at_anchor +0.010;
small losses on longlining −0.008 and rendezvous_wait −0.010. Full table:
`work/reports/ensemble_per_class.csv`.

---

## 4. Edge-score fusion (nested stacker) — NOT adopted, with a nuance

Inputs per the PAIRWISE review rules, enforced in code: `split` / `score_source` / `domain` keys
**dropped**; the **all-NaN identity_swap columns dropped**; NaN edge score (ship with no encounter
edge) enters the stacker as **0.0** — the documented RELATIVISE NaN→0.0 stacker-input convention
(a stacker-input convention, not a feature imputation; the underlying edge artifact keeps NaN).
rescue_assist is tested only as a weak tie-breaker variant.

| stacker variant (StandardScaler + multinomial logistic, nested CV) | OOF macro-F1 | Δ vs soft_mean | FT dF1 | CT dF1 | RA dF1 |
|---|---:|---:|---:|---:|---:|
| logits only (no edge features — vehicle sanity check) | 0.3048 | −0.0331 | +0.0090 | +0.0224 | −0.1272 |
| logits + FT/CT max/sum | 0.3073 | −0.0306 | +0.0018 | +0.0422 | −0.1269 |
| logits + FT/CT + RA (weak tie-breaker) | 0.3106 | −0.0273 | +0.0027 | +0.0422 | −0.0722 |

Reading (all deltas vs the soft-vote ensemble):

1. **The vehicle is the problem, not the edge scores.** Even with NO edge features the stacker
   loses 3.31 macro-F1 points vs the plain mean: a refit logistic on 18 logits trades rare-class
   recall for head-class top-1 (0.519 vs 0.477) — exactly the trade E8 forbids optimising for.
2. **Within the same vehicle, the FT/CT edge scores add +0.0025 macro-F1** (0.3073 vs 0.3048) and
   +0.020 catch_transshipment F1 — the PAIRWISE edge signal survives the stacker, it just cannot
   rescue the vehicle.
3. **RA as a tie-breaker does not work** (RA F1 still −0.07 vs soft_mean; the 5-positive detector
   mostly adds noise). The RA weak variant is rejected.
4. **Decision:** no ensemble-level fusion. The frozen Section 5 base stays the soft-vote ensemble;
   the FT/CT edge scores should be offered to Section 5 as direct per-ship features (max/sum,
   NaN-preserving), where their OOF evidence (AP 0.86 / 0.75) was already established in PAIRWISE.

---

## 5. Frozen artifacts (the Section 5 base)

| artifact | rows | md5 | tracking |
|---|---|---|---|
| `work/reports/ensemble_oof_probs.parquet` | 25,000×22 (`ship_id, fold, y, pred` + 18 probs) | `d8c18c0871b1757543e84cfae7fb0f25` | gitignored, regenerable |
| `work/reports/ensemble_test_probs.parquet` | 15,000×20 (`ship_id, pred` + 18 probs) | `b777de0cf92384bfbfac412789304349` | gitignored, regenerable |
| `work/reports/ensemble_member_oof.parquet` | 25,000×57 (3 members × 18 probs + keys) | `ce182dc6554ea00f7efc6802ffb0717f` | gitignored, regenerable |
| `work/reports/ensemble_manifest.csv` | provenance + hashes for all of the above and the committed references | — | **tracked** |

Because the chosen method is the soft-vote mean and the member re-derivation is bit-faithful, the
frozen OOF/test parquets are **byte-identical to the committed baseline ensemble parquets** (same
md5) — the Section 5 base is exactly the artifact BASE already validated, now with per-member
probabilities additionally available for Section 5 experiments. No submission file was written or
changed; no threshold or multiplier was tuned here.

---

## 6. PAIRWISE review items folded (spec item 5)

1. **Two-run md5 evidence** — PAIRWISE's two runs were md5-compared at commit time and all ten
   artifacts matched; the md5s are restated in §2 of this report, and this task adds its own
   two-run evidence (§7).
2. **Key-drop rule** — `split` / `score_source` / `domain` (and `n_edges`) are dropped from
   `pairwise_ship_scores.parquet` before any model consumption; enforced in `edge_matrix()` and
   logged at runtime.
3. **RELATIVISE NaN→0.0 convention** — documented here and in the script docstring: within the
   stacker ONLY, a NaN edge score means "no encounter edge" and enters as 0.0; the shipped edge
   artifact itself keeps NaN (no imputation), and any Section 5 feature use should keep NaN.
4. **All-NaN identity_swap dropped** — asserted and dropped in code (the detector was untrainable).

---

## 7. Determinism

Two consecutive full runs of `ensemble_consolidate.py` (~15 min each) produce **byte-identical**
artifacts (md5-verified across runs): the member OOF parquet, the frozen OOF/test parquets, the
chosen-ensemble manifest and every metrics CSV including the deterministic log. Mechanism: the
baseline recipe's deterministic LightGBM/XGBoost settings, fixed fold order, `mergesort` ordering,
and the deterministic simplex grid / logistic solver. Wall-clock seconds are printed to the console
only and excluded from the log (repo convention).

---

## 8. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of | **inherited** | this task consumes committed label-free feature artifacts (FE1 members) and model predictions; no new side-table join is performed |
| **E2** nested cross-fitting | **respected** | member OOF probs are cross-fitted on the C1 folds; the weighted-average weights are fitted per fold on the OTHER folds only; the stacker is fitted per fold on the other folds' OOF logits; the only whole-OOF fits are the disclosed frozen final artifacts (weights/stacker for test scoring), never used for selection |
| **E3** pair-label discipline | **n/a / respected** | no partner label anywhere; edge scores are per-ship aggregates of pair-level model predictions (labels never entered PAIRWISE features); C1 fold grouping untouched |
| **E4** reproducibility | **honoured** | two-run byte-identical, deterministic log, script committed |
| **E5** Kaggle privacy | **n/a / honoured** | no token, no upload, no external data |
| **E6/E7** sentinels/duplicates | **inherited** | member features come from FE1 (E6/E7 applied there); no new ping-level computation in this task |
| **E8** weights/thresholds | **respected** | class-balanced member weights unchanged from BASE; no threshold or multiplier tuned in this task; the rank_mean over-correction and the stacker's top-1/macro trade are both reported and rejected on E8 grounds |
| **E9** sample_submission/LB | **honoured** | never read; no submission change |
| **E10** audit | **this table** | no new label analysis beyond the TRAIN-only target/evaluation; the re-derivation of committed artifacts is a disclosed reproducibility check (E10 W4) |

---

## 9. What is next

1. Section 5 works on the frozen soft-vote ensemble: per-class thresholds/multipliers (the main
   lever), with the FT/CT edge scores as candidate NaN-preserving features — evaluated with the
   same nested discipline.
2. If a fusion vehicle is retried, it should preserve the ensemble's calibration (e.g. per-class
   additive log-offsets fitted nested, rather than a full logistic refit).
3. rank_mean and the RA tie-breaker are closed: both rejected on OOF evidence.
