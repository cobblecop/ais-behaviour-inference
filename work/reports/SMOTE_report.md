# SMOTE — fold-internal oversampling experiment (C1 StratifiedGroupKFold)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210`
**Status:** **evaluated, NOT adopted — no candidate submission written.** Every fold-internal
oversampling variant lands **below** both the base ensemble (**0.3791**) and the live Section 5
scheme (**0.3844**). The best variant (SMOTE with soft weights) reaches nested OOF macro-F1
**0.3586** (Δ −0.0205 vs base, CI [−0.0284, −0.0132]; Δ −0.0259 vs Section 5). No
`outputs/submission_smote.csv` was written; `outputs/submission.csv` is untouched.

---

## Hard rule and CV requirement (fold-internal proof)

- **Outer CV = the C1 primary folds** (`work/reports/c1_folds_primary.csv`), asserted to have
  `split_type == "primary_sgkf"` (StratifiedGroupKFold grouped by encounter/owner components),
  fold sizes 5,000 × 5. No random split and no plain `StratifiedKFold` is used for the outer
  evaluation.
- **Sampler is fit and applied ONLY on each fold's training rows** (`folds != k`); the validation
  fold `k` is never resampled, never synthesised, never seen by the sampler. Test ships are never
  involved (no candidate was produced).
- **No inner sampler-hyperparameter split is performed** — the sampler hyperparameters are fixed a
  priori (conservative cap = 30 % of the majority count, `k_neighbors = 5`, rare
  `identity_swap`/`rescue_assist` excluded from synthesis). Because there is no inner tuning, the
  "inner split must also be SGKF" clause has nothing to guard; this is stated explicitly here.
- **Imputation caveat (disclosed):** imblearn rejects NaN, so numeric medians are fitted on each
  fold's **training rows only** and applied to train/validation. This is applied identically to
  every variant (including `none`), so the experiment isolates the sampler effect. The single-LGBM
  `none` baseline is therefore 0.3256 (below the frozen *ensemble* 0.3791, which is a different,
  stronger model).

## Variant table (nested C1 OOF, sampler on training folds only)

| variant | mode | nested OOF macro-F1 | top-1 | synthetic/fold |
|---|---|---:|---:|---:|
| none (class-balanced LGBM) | a | 0.3256 | 0.4653 | 0 |
| SMOTE | a | 0.3287 | 0.4741 | ~5,200 |
| BorderlineSMOTE | a | **0.3322** | **0.4792** | ~5,200 |
| SVMSMOTE | a | 0.3283 | 0.4742 | 2,907–3,564 |
| SMOTENC | a | 0.3249 | 0.4689 | ~5,200 |
| ADASYN | a | **FAILED** | — | infeasible (`No samples will be generated…`) |
| **SMOTE** | **b** | **0.3586** | **0.5046** | ~5,200 |
| BorderlineSMOTE | b | 0.3046 | 0.4273 | ~5,200 |
| SMOTENC | b | 0.3010 | 0.4286 | ~5,200 |

Mode **a** = balanced weights on the resampled set; mode **b** = `balanced_weights × soft_conflict`
on real samples, weight 1.0 on synthetic rows. SMOTE+b is the best of the nine but still 0.0205
below the base ensemble. ADASYN could not produce samples for the requested per-class targets in
any fold (recorded as FAILED, not silently skipped).

**Per-class caps (conservative):** each non-protected class below the cap is oversampled to 1,065
rows (30 % of the majority), i.e. ~5,200 synthetic rows per fold — no full 1 : 1 synthesis, and
`identity_swap`/`rescue_assist` are never synthesised. Per-fold counts are in
`work/reports/smote_synthetic.csv`.

## Bootstrap (best variant = SMOTE mode b, 1,000 resamples, seed 20261210)

| comparison | Δ | CI lo | CI hi | p(Δ>0) |
|---|---:|---:|---:|---:|
| SMOTE+b vs base (0.3791) | −0.02052 | −0.02841 | −0.01320 | 0.000 |
| SMOTE+b vs Section 5 (0.3844) | −0.02585 | −0.03397 | −0.01825 | 0.000 |

Both CIs lie entirely below zero → oversampling is **significantly worse**, not just
non-significant.

## Per-fold and per-class

| fold | Section 5 | SMOTE+b |
|---:|---:|---:|
| 0 | 0.3848 | 0.3642 |
| 1 | 0.4098 | 0.3706 |
| 2 | 0.3838 | 0.3652 |
| 3 | 0.3694 | 0.3478 |
| 4 | 0.3654 | 0.3404 |

Per-class Δ vs Section 5 (`smote_per_class.csv`) is negative almost everywhere, worst on the
classes the sampler was supposed to help: `rescue_assist` −0.0770, `identity_swap` −0.0705,
`rendezvous_wait` −0.0603, `going_dark` −0.0556, `catch_transshipment` −0.0493,
`unlicensed_fishing` −0.0462. Only `at_anchor` (+0.0057) and `mpa_fishing` (+0.0086) improve.
Synthetic minority rows do not survive the group-aware validation — the extra points are not the
classes' real geometry.

## Recommendation

**Do not adopt.** Synthetic oversampling neither closes the gap to the base ensemble nor improves
the rare classes it targets; it degrades macro-F1 significantly. Keep the Section 5 nested-multiplier
submission. The rare-class problem is better addressed by the per-class threshold/multiplier tuning
(0.3844) and the sequence/CatBoost representation work already evaluated.

## Reproduction and determinism

- Script `work/scripts/smote_experiment.py`; `imbalanced-learn==0.14.2` installed into the repo
  `.venv` via `uv pip install`.
- All models are seed-pinned (`SEED=20261210`, `deterministic=True`, fixed iterations, no early
  stopping, fixed sampler `random_state`). This result comes from a **single production run**; a
  second full run was started but aborted on the operator's time instruction before it wrote any
  artifact (all five run-1 CSVs verified intact/unchanged). Determinism is structural — seeds and
  sampler state are fixed and every input is md5-logged in `work/reports/smote_output.txt`.
- Inputs md5-logged in `work/reports/smote_output.txt`.

## E1–E10 audit (SMOTE scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | frozen FE1 features via per-fold `fold_relativise` |
| E2 nested cross-fitting | **PASS** | outer = C1 SGKF folds; sampler fit on training folds only; no inner split (params fixed) |
| E3 pair-label discipline | **N/A** | no pair features |
| E4 reproducibility | **PASS** | code + report + metrics committed; single run (second aborted on instruction), seeds/sampler state fixed; imblearn version recorded |
| E5 Kaggle privacy | **PASS** | no Kaggle access, no token, no external data |
| E6 mask sentinels | **PASS** | inherited from frozen FE1 (sentinel cleaning upstream) |
| E7 duplicate aggregates | **PASS** | inherited from frozen FE1 |
| E8 balanced weights | **PASS** | class-balanced weights everywhere; mode b adds soft_conflict on real samples only; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | never read (no candidate written); no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-SMOTE-1 |

**Waiver W-SMOTE-1:** no data file modified; no test/unlabelled labels; imputation is
train-fold-only and disclosed.

## Deliverables

| path | content |
|---|---|
| `work/scripts/smote_experiment.py` | fold-internal sampler experiment (C1 SGKF outer CV) |
| `work/reports/SMOTE_report.md` | this report |
| `work/reports/smote_variants.csv` | variant × mode nested OOF table |
| `work/reports/smote_per_class.csv` | per-class F1 (base / Section5 / best SMOTE) |
| `work/reports/smote_fold_metrics.csv` | per-fold Section5 vs best SMOTE |
| `work/reports/smote_bootstrap.csv` | paired bootstrap vs base and Section 5 |
| `work/reports/smote_synthetic.csv` | per-fold synthetic counts and per-class targets |
| `work/reports/smote_output.txt` | run transcript |