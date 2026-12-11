# SMOTE-ENS — Section 5 ensemble retrained with fold-internal SMOTE + cleaned data

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210`
**Env:** repo-local `.venv` via `uv run` (`imbalanced-learn 0.14.2`, `catboost 1.2.10`)
**Status:** **evaluated, NOT adopted — no candidate submission written.** Retraining the full
Section 5 ensemble (LGBM-A, LGBM-B, XGBoost, CatBoost) with fold-internal SMOTE + `soft_conflict`
weights + cleaned labels gives nested OOF macro-F1 **0.3659** (−0.0185 vs live Section 5
**0.3844**; CI [−0.0251, −0.0120]). Adding the sequence rescue-only selective blend raises it to
**0.3724**, still −0.0121 vs live (CI [−0.0196, −0.0043]) and below the sequence rescue-only
reference 0.3879. Both CIs lie entirely below zero. `outputs/submission.csv` is untouched;
`outputs/submission_smote_ens.csv` was **not** written.

---

## Why this run (the confound)

The earlier `SMOTE` sweep tested **only LGBM-A** (single model, `none` 0.3256 → SMOTE+b 0.3586)
and never tested no-SMOTE + soft cleaned weights on an ensemble. So the "SMOTE helps" reading was
confounded with (a) cleaning and (b) a weak single-model reference. This run removes the confound:
same FE1 features, same C1 folds, the **actual four Section 5 members**, cleaned labels and
`soft_conflict` weights fixed, and SMOTE applied fold-internally before the Section 5 tuner and the
sequence rescue-only blend. Result: on the real ensemble the SMOTE gain disappears — the ensemble
lifts the SMOTE point estimate to 0.3659 only because every member is stronger than single LGBM-A,
and the live **non-SMOTE** ensemble with Section 5 tuning is 0.0185 better.

## Fold-internal proof (hard rule)

- **Outer CV = the C1 primary folds** (`work/reports/c1_folds_primary.csv`), asserted to have
  `split_type == "primary_sgkf"` only (StratifiedGroupKFold grouped by encounter/owner components),
  5 folds × 5,000. No random split, no plain `StratifiedKFold`.
- **The sampler is fit and applied only on each fold's training rows** (`folds != k`, 20,000 rows);
  the validation fold (5,000 rows) is never resampled, never synthesised, never seen. Test ships are
  never resampled. Per-fold synthetic counts are in `smote_ens_synthetic.csv` (5,199–5,203 rows,
  26.0 % of the training fold).
- **Fixed sampler params, no inner split:** SMOTE `k_neighbors=5`, each non-protected class below
  the cap oversampled to **30 % of the training-fold majority count** (1,065 rows);
  `identity_swap` and `rescue_assist` are **never** synthesised. Because there is no inner
  hyperparameter search, there is no inner split to guard.
- **Weights:** real rows `balanced_weights(train fold) × soft_conflict`; synthetic rows weight 1.0.
  Imputation (SMOTE rejects NaN) is fitted on each fold's training rows only and applied to
  train/validation, identically for every member.
- Labels: `train_labels.csv` is the target; the cleaning plan is the frozen CONFLEARN
  `soft_conflict` weight (original labels kept; suspicious rows downweighted). No test/unlabelled
  labels, no `sample_submission` label values.

## A/B/C table (nested C1 OOF)

| | model | macro-F1 | top-1 | Δ vs A | 95 % CI (paired bootstrap) |
|---|---|---:|---:|---:|---|
| **A** | live Section 5 (nested multipliers + rescue α) | **0.3844** | 0.5103 | — | — |
| | *SMOTE ensemble, raw argmax (nested cat-weight)* | 0.3639 | 0.4926 | −0.0205 | — |
| | *SMOTE ensemble, equal 4-way soft-vote (reference)* | 0.3568 | 0.4978 | −0.0276 | — |
| **B** | SMOTE ensemble + Section 5 nested tuning | 0.3659 | 0.4949 | −0.0185 | [−0.0251, −0.0120] |
| **C** | B + sequence rescue-only selective blend | **0.3724** | 0.4941 | **−0.0121** | **[−0.0196, −0.0043]** |

A is reconstructed exactly from `section5_multipliers.csv` (asserted 0.3844). The ensemble blend
uses the live Section 5 base structure: 3-member soft-vote (LGBM-A/B/XGB) + CatBoost with a nested
add weight fitted on folds ≠ k (weights 0.50/0.45/0.70/0.45/0.50), then the same nested per-class
multiplier grid `[0.4, 2.5]` with log-space L2 shrinkage (λ = 0.02, 4 sweeps) and the rescue OVR
α ∈ {0,.1,…,0.6}; fold k is scored only with fold-k-fitted parameters. C replaces **only** the
`rescue_assist` column with `w · ((1−β)·P_ens_rescue + β·P_seq_rescue)`, β/w fitted on folds ≠ k
(β = 1.0/0.9/0.9/0.9/1.0, w = 1.48/0.59/0.59/0.59/1.48). Median test rule throughout.

## Per-fold

| fold | A Section 5 | B SMOTE ens | C + seq rescue |
|---:|---:|---:|---:|
| 0 | 0.3848 | 0.3610 | 0.3653 |
| 1 | 0.4098 | 0.3875 | 0.3913 |
| 2 | 0.3838 | 0.3633 | 0.3673 |
| 3 | 0.3694 | 0.3516 | 0.3554 |
| 4 | 0.3654 | 0.3545 | 0.3610 |

SMOTE is worse than live in **all five folds**; the sequence rescue-only blend improves on B in all
five but never reaches A.

## Per-class (Δ vs live Section 5)

SMOTE **degrades 16 of 18 classes**; the two exceptions are `mpa_fishing` +0.0084 and
`rescue_assist` under C only (+0.0893, recovering part of the −0.0699 that SMOTE itself causes).

| class | n | A F1 | B F1 | C F1 | ΔC |
|---|---:|---:|---:|---:|---:|
| rescue_assist | 97 | 0.2410 | 0.1711 | 0.3303 | **+0.0893** |
| mpa_fishing | 542 | 0.1960 | 0.2045 | 0.2042 | +0.0081 |
| at_anchor | 2837 | 0.6534 | 0.6369 | 0.6369 | −0.0164 |
| cargo_transit | 4441 | 0.6144 | 0.6050 | 0.6050 | −0.0094 |
| catch_transshipment | 595 | 0.3130 | 0.2838 | 0.2838 | −0.0291 |
| drifting_breakdown | 757 | 0.3562 | 0.3514 | 0.3089 | −0.0473 |
| going_dark | 579 | 0.3104 | 0.2723 | 0.2726 | −0.0378 |
| gps_spoofing | 459 | 0.3293 | 0.3145 | 0.3145 | −0.0148 |
| identity_swap | 78 | 0.1205 | 0.1149 | 0.1149 | −0.0055 |
| longlining | 2086 | 0.3645 | 0.3383 | 0.3379 | −0.0266 |
| purse_seining | 1723 | 0.7166 | 0.6989 | 0.6991 | −0.0174 |
| rendezvous_wait | 1009 | 0.3782 | 0.3699 | 0.3699 | −0.0083 |
| research_survey | 1090 | 0.1921 | 0.1700 | 0.1700 | −0.0222 |
| sanctions_tanker | 438 | 0.3351 | 0.3043 | 0.3043 | −0.0308 |
| tanker_transit | 3461 | 0.5169 | 0.5113 | 0.5115 | −0.0053 |
| trawling | 3466 | 0.6622 | 0.6611 | 0.6613 | −0.0010 |
| unlicensed_fishing | 708 | 0.2710 | 0.2420 | 0.2420 | −0.0289 |
| fuel_transfer | 634 | 0.3489 | 0.3365 | 0.3352 | −0.0137 |

Full precision in `smote_ens_per_class.csv`.

## Paired bootstrap (1,000 resamples, seed 20261210, ship-level)

| comparison | Δ | CI lo | CI hi | p(Δ>0) |
|---|---:|---:|---:|---:|
| B vs live Section 5 | −0.01848 | −0.02505 | −0.01204 | 0.000 |
| C vs live Section 5 | −0.01207 | −0.01964 | −0.00432 | 0.000 |

Both intervals exclude zero on the negative side — SMOTE-ensembling is **significantly worse**, not
merely non-significant. C also remains below the sequence rescue-only reference (0.3879), and the
rescue-only gain (+0.089 macro contribution on 97 rows) is not enough to offset the broad losses.

## Synthetic ratios (fold-internal, never on validation)

| fold | real | synthetic | ratio | classes synthesised |
|---:|---:|---:|---:|---|
| 0 | 20,000 | 5,202 | 26.01 % | 10 |
| 1 | 20,000 | 5,203 | 26.02 % | 10 |
| 2 | 20,000 | 5,201 | 26.01 % | 10 |
| 3 | 20,000 | 5,201 | 26.01 % | 10 |
| 4 | 20,000 | 5,199 | 26.00 % | 10 |

Every capped class targets 1,065 rows (30 % of the 3,550-row majority); `identity_swap` (78) and
`rescue_assist` (97) are excluded. Per-class generated counts are in `smote_ens_synthetic.csv`.

## Adoption decision

**Not adopted.** The rule was: nested OOF beats 0.3844 **and** the paired-bootstrap CI excludes 0.
C = 0.3724 < 0.3844 with CI [−0.0196, −0.0043]. No `outputs/submission_smote_ens.csv` was written;
`outputs/submission.csv` is byte-untouched. Recommendation: keep the live Section 5 submission;
fold-internal SMOTE is a dead end for this dataset under group-aware validation, and the rare-class
problem is better served by the probability-level tuning (0.3844) and the sequence rescue signal
(which still needs a denser evaluation to clear its own macro CI).

## Reproduction and determinism

- Script `work/scripts/smote_ensemble.py`; run transcript `work/reports/smote_ens_output.txt`.
- All models seed-pinned (`SEED=20261210`, LightGBM `deterministic=True`, XGBoost fixed hist params,
  CatBoost fixed `random_seed`/iterations, no early stopping anywhere); SMOTE `random_state=SEED`.
- **Single production run** (the operator stopped a second full run as unnecessary under the time
  box before it wrote any artifact; all six run-1 CSVs verified intact/unchanged by md5 after the
  stop). Determinism is structural — every seed and sampler state is fixed, all member configs are
  fixed-iteration with `deterministic=True`/no early stopping, and the tuner is a fixed-order grid
  search (the bootstrap is fixed-seed) — but no second-run byte-identity check was completed.
- Inputs are md5-logged at the top of `work/reports/smote_ens_output.txt`.

## E1–E10 audit (SMOTE-ENS scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | frozen FE1 features via per-fold `fold_relativise`; no new raw feature |
| E2 nested cross-fitting | **PASS** | outer = C1 SGKF folds; sampler fit on training folds only; multiplier/α/β/w fitted on folds ≠ k; median test rule; no inner split (sampler params fixed a priori) |
| E3 pair-label discipline | **N/A** | no pair labels/features used |
| E4 reproducibility | **PASS** | code + report + metrics committed; single production run (second stopped on instruction), seeds/sampler state fixed; imblearn/catboost versions recorded |
| E5 Kaggle privacy | **PASS** | no Kaggle access, no token, no external data |
| E6 mask sentinels | **PASS** | inherited from frozen FE1 |
| E7 duplicate aggregates | **PASS** | inherited from frozen FE1; imputation train-fold-only |
| E8 balanced weights | **PASS** | balanced weights on real rows × `soft_conflict`, 1.0 on synthetic; per-class multipliers + rescue α/β nested; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | no candidate written; no leaderboard; sample_submission untouched |
| E10 audit + waivers | **PASS** | this section; W-SMOTE-ENS-1 |

**Waiver W-SMOTE-ENS-1:** no data file modified; no test/unlabelled labels; SMOTE and imputation are
training-fold-only and disclosed; sequence probabilities are label-free model predictions.

## Deliverables

| path | content |
|---|---|
| `work/scripts/smote_ensemble.py` | fold-internal SMOTE ensemble + Section 5 nested tuner + seq rescue-only + guarded candidate writer |
| `work/reports/SMOTE_ENS_report.md` | this report |
| `work/reports/smote_ens_metrics.csv` | A / raw / B / C nested OOF table |
| `work/reports/smote_ens_per_class.csv` | per-class F1 for A / B / C |
| `work/reports/smote_ens_fold_metrics.csv` | per-fold A/B/C + fitted cat weight, rescue α/β/w |
| `work/reports/smote_ens_bootstrap.csv` | paired bootstrap vs live Section 5 |
| `work/reports/smote_ens_params.csv` | per-fold and median multipliers + blend parameters |
| `work/reports/smote_ens_synthetic.csv` | per-fold synthetic counts and per-class targets |
| `work/reports/smote_ens_output.txt` | run transcript (md5-logged inputs) |
