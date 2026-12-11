# CATBOOST-OVR — CatBoost multiclass + one-vs-rest rare-class models (Section 5, step 1)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210` everywhere (never 42/0)
**Env:** repo-local `.venv` via `uv run` (catboost 1.2.10, lightgbm 4.7.0, scikit-learn 1.9.1)
**Status:** **succeeded** — CatBoost OOF macro-F1 **0.3757** (primary) / **0.3756** (nested) vs
the frozen cleaned soft-vote ensemble **0.3698**; standalone gains **not significant** (p≈0.92),
but the **nested-weight ensemble-add is significant: 0.3791, Δ +0.00928, CI [+0.00334,
+0.01578], p = 0.999**. One OVR rare-class detector (rescue_assist) clears its baseline with
CI support. **OVR-FIX applied:** the OVR per-fold OOF fits now use fold k's own CONFLEARN
cleaning plan (`plan_k["soft_conflict"]`, identical to the CatBoost *nested* pass) instead of
the global full-train `soft_w_full`; CatBoost results are byte-identical to the pre-fix run
(md5-for-md5). Submission unchanged; no data modified.

---

## Headline

| question | answer |
|---|---|
| CatBoost standalone | OOF macro-F1 **0.3757** (primary), **0.3756** (nested) vs ensemble ref **0.3698** |
| standalone significance | Δ +0.00589, CI [−0.00262, +0.01428], p = 0.919 → **NOT significant** (CI spans zero) |
| ensemble-add, equal soft-vote | 0.3725, Δ +0.00264, CI [−0.00091, +0.00695], p = 0.906 → **not significant** |
| **ensemble-add, nested weights** | **0.3791, Δ +0.00928, CI [+0.00334, +0.01578], p = 0.999 → SIGNIFICANT**, better in all 5 folds |
| best OVR detector | **rescue_assist**: AP 0.2061 vs baseline 0.1527 (**+0.0534**, CI [0.0146, 0.0913], p = 0.996) |
| not separable | **identity_swap**: OVR AP 0.0232 vs baseline 0.0615 — the OVR detector is worse; OVR-inseparable only |
| submission | **unchanged** — all probs saved as artifacts only |

**Recommendation (two parts):**
1. **Adopt the nested-weight ensemble-add** (CatBoost + frozen ensemble, weight 0.3791 nested
   OOF macro-F1) for Section 5 — the only scheme with CI-supported improvement.
2. **Adopt only the rescue_assist OVR score** (AP 0.2061, Δ +0.0534) as an override/boost
   signal; **reject all other OVR scores** (the ensemble's own class probabilities are equal or
   better for 5 of 6 rare classes).

---

## A. CatBoost multiclass (deterministic, SEED 20261210)

CatBoost 1.2.10 CPU, `allow_writing_files=False`, `random_seed=20261210`, fixed iterations
(500), **no early stopping on the outer validation fold** (E1/E2 compliant). Features: FE1 =
53 KEEP + 55 REL via `fold_relativise` on the exact C1 primary folds. Weights: `soft_conflict`
from `conflearn_cleaned_labels.csv` — the **primary** pass uses the global full-train plan
(disclosed global-weight artifact); the **nested** pass re-derives fold k's plan from folds ≠ k
only (12,989 rows at weight 1.0; 3,716 hard-deleted under plan; 175 rare rows protected).

**Per-fold OOF macro-F1:**

| fold | catboost_primary | catboost_nested | ensemble ref | add_nested_weight |
|---|---:|---:|---:|---:|
| 0 | 0.3848 | 0.3836 | 0.3672 | 0.3834 |
| 1 | 0.3878 | 0.3960 | 0.3832 | 0.3991 |
| 2 | 0.3774 | 0.3728 | 0.3783 | 0.3813 |
| 3 | 0.3611 | 0.3619 | 0.3609 | 0.3644 |
| 4 | 0.3608 | 0.3573 | 0.3554 | 0.3597 |
| **OOF** | **0.3757** | **0.3756** | **0.3698** | **0.3791** |

**Paired bootstrap vs the cleaned soft-vote ensemble (1,000 resamples, seed 20261210):**

| comparison | Δ | CI lo | CI hi | p(Δ>0) | verdict |
|---|---:|---:|---:|---:|---|
| catboost_primary vs ensemble | +0.00589 | −0.00262 | 0.01428 | 0.919 | not significant |
| catboost_nested vs ensemble | +0.00590 | −0.00231 | 0.01457 | 0.914 | not significant |
| add_equal_softvote vs ensemble | +0.00264 | −0.00091 | 0.00695 | 0.906 | not significant |
| **add_nested_weight vs ensemble** | **+0.00928** | **+0.00334** | **+0.01578** | **0.999** | **SIGNIFICANT — adopt** |

CatBoost alone does not beat the ensemble; added with nested weights it does, and the gain is
positive in every fold.

**Artifacts:** `catboost_oof_probs.parquet` (25,000×22), `catboost_nested_oof_probs.parquet`,
`catboost_test_probs.parquet` (15,000×20), `ensemble_add_equal_oof_probs.parquet`,
`ensemble_add_equal_test_probs.parquet`, `ensemble_add_weighted_oof_probs.parquet`,
`ensemble_add_weighted_test_probs.parquet`
(candidate A/B parquets, gitignored), `catboost_metrics.csv`, `catboost_fold_metrics.csv`,
`catboost_per_class.csv`, `catboost_bootstrap.csv`.

---

## B. One-vs-rest rare-class models

Binary LightGBM one-vs-rest on FE1 features (+ FT/CT edge scores where available), fixed
iterations, C1 primary OOF, test scores from full-train fit. Baseline: the ensemble's own class
probability per rare class. Paired bootstrap on OOF AP, 1,000 resamples, seed 20261210.

**OVR-FIX weight provenance (E2).** The per-fold OOF fits use **fold k's own CONFLEARN cleaning
plan** — `w = balanced_binary(y_k) * plan_k["soft_conflict"]`, where `plan_k` is re-derived from
folds ≠ k only (exactly the CatBoost *nested* protocol); rare rows are protected at 1.0. The
pre-fix script instead multiplied by the global full-train `soft_w_full`, leaking the outer
fold's cleaning decision across the fold boundary. Only the **final full-train fit** (which
scores the unlabelled/test pools for `ovr_ship_scores.parquet`) still uses the global
`soft_conflict` weights — documented, since there is no held-out fold at that stage. CatBoost
primary likewise remains a *disclosed global-weight artifact*; CatBoost nested is the per-fold
OOF CL result. AP/CI numbers below are the corrected per-fold-weight values.

| rare class | n | AP OVR | AP ensemble | Δ AP | 95% CI | p(Δ>0) | verdict |
|---|---:|---:|---:|---:|---|---:|---|
| **rescue_assist** | 97 | **0.2061** | 0.1527 | **+0.0534** | [+0.0146, +0.0913] | **0.996** | **ADOPT** |
| gps_spoofing | 459 | 0.3306 | 0.3397 | −0.0091 | [−0.0233, +0.0084] | 0.183 | not better — reject |
| unlicensed_fishing | 708 | 0.2305 | 0.2514 | −0.0209 | [−0.0319, −0.0090] | 0.001 | worse — reject |
| mpa_fishing | 542 | 0.1756 | 0.1901 | −0.0145 | [−0.0294, +0.0003] | 0.028 | worse — reject |
| sanctions_tanker | 438 | 0.2764 | 0.3027 | −0.0263 | [−0.0400, −0.0107] | 0.001 | worse — reject |
| identity_swap | 78 | 0.0232 | 0.0615 | −0.0383 | [−0.0840, −0.0043] | 0.001 | worse — not separable |

**OVR-FIX before → after** (same folds/seed/features; weight provenance is the only change):
rescue_assist 0.2220 → **0.2061** (still the only ADOPT, CI still excludes zero), identity_swap
0.0273 → 0.0232, sanctions_tanker 0.2796 → 0.2764, gps_spoofing 0.3401 → 0.3306, mpa_fishing
0.1754 → 0.1756, unlicensed_fishing 0.2408 → 0.2305. The qualitative verdicts are unchanged;
the honest per-fold OOF AP is slightly lower for most classes (the global weights had mildly
overstated the OVR detectors).

**Honest negative results:**
- **identity_swap is OVR-inseparable only.** The OVR AP (0.0232) is *worse* than the ensemble's
  own class probability (0.0615), and the edge-score-only AP is 0.0031 (random). This says the
  one-vs-rest detector cannot beat the ensemble — **not** that the class is unlearnable from
  other signals. With n=78 protected rows and no usable track-discontinuity features in this
  build, this detector adds nothing; do not chase it in the OVR arm.
- **Track-discontinuity heuristic scores ARE present** for the two classes that have FT/CT edge
  columns — `ap_edge_score_only` = 0.0031 (identity_swap) and 0.1236 (rescue_assist) in
  `ovr_metrics.csv` — and are **blank for the other four** classes (no FT/CT edge score is
  defined for them). The edge score alone is far weaker than the OVR model in both cases.
- **gps_spoofing is not better** (Δ −0.0091, CI spans zero) — the OVR model adds nothing over
  the ensemble; the pre-fix "exactly flat +0.0004" reading was a global-weight artefact.
- The 4 remaining OVR models are strictly worse than the ensemble's own probabilities.

**Per-ship OVR scores** for train/unlabelled/test saved as a label-free artifact (no label,
fold, or prediction column — validated): `work/reports/ovr_ship_scores.parquet` (65,000×9).

**Per-class CatBoost F1 context** (`catboost_per_class.csv`): rescue_assist F1 rises from
0.1488 (ensemble) to 0.2460 (primary) / 0.2755 (nested) — consistent with the AP gain.

---

## Reproduction & incident log

### Run 1 — row-misalignment bug (disclosed, fixed, verified)
The initial run selected fold rows with `.iloc[trf]` (train-block-relative indices) directly on
the full 65,000-row feature frame, misaligning features vs labels: all models degenerated to
macro-F1 ≈ 0.047 (near-random), with predictions concentrated on a few classes. **Root cause:**
`conflearn.assemble_fold` builds a 65,000-row X and selects via absolute positions
`np.where(tr_mask)[0][tr_idx]`; my script used relative indices instead. **Fix:** all fold
selections converted to `X.iloc[tr_pos[trf]]` / `X.iloc[tr_pos[va]]`. **Verification:** the
exact fold-0 LGBM-A probe that previously gave 0.0516 now gives **0.3562** vs the committed
0.3588 (seed variance; correct ballpark). Run 1's log was discarded; no artifacts were
committed from it.

### Run 2 — production run, crash at final save (artifacts valid)
All compute completed (5 folds × primary+nested CatBoost, 6 OVR classes × 5 folds, ensemble-add,
bootstrap, OVR bootstrap); all validation checks PASSed; all data artifacts written (17:44).
The process then crashed at the **final manifest-save step only**: the manifest loop hashed
`LOG_PATH` before that file existed (self-referential — stdout was redirected to
`work/logs/`, not `LOG_PATH`). **No compute or data artifact was lost.**
**Fix:** committed script now excludes `LOG_PATH` from the in-process manifest and guards with
`exists()`. **Repair:** `catboost_ovr_output.txt` (run 2 stdout verbatim + repair note) and
`catboost_manifest.csv` (16 artifacts, md5s) were regenerated from on-disk artifacts by a
repair script; all 9 consumed input md5s re-verified against run 2's logged md5s — **zero
mismatches** (byte-identical consumption confirmed).

### OVR-FIX — per-fold OOF cleaning weights for the OVR detectors (disclosed, fixed, verified)
The original OVR per-fold fits multiplied by the global full-train `soft_w_full` instead of
fold k's own re-derived plan, so the outer fold's label-noise cleaning decision leaked into its
own OOF score (E2 violation for the OVR arm only). **Fix:** the per-fold weights are now
`balanced_binary(y_bin) * plan_k["soft_conflict"]` with `plan_k` re-derived from folds ≠ k only
— byte-for-byte the same cleaning plan used by the CatBoost *nested* pass. The final
full-train OVR fit (unlabelled/test scoring) intentionally keeps the global `soft_conflict`
weights (no held-out fold exists there) and is disclosed. CatBoost primary (global weights) and
CatBoost nested (per-fold) are unchanged, and every CatBoost / ensemble-add artifact is
**byte-identical** across the pre-fix and post-fix runs (md5s unchanged). Also removed a dead,
broken module-level `MANIFEST_FILES` block (undefined names → `NameError`) that had been
introduced after the production run, and moved the OVR paired-AP bootstrap into the pipeline so
`ovr_bootstrap.csv` is regenerated deterministically rather than by an ad-hoc probe.

### CATBOOST-OVR review fixes (folded in)
- `catboost_fold_metrics.csv` no longer contains the duplicated `ensemble_cleaned_ref` rows
  (the reference model was emitted by both the multiclass loop and the ensemble-add loop with
  identical values); the writer now dedupes on `(model, fold)` — 30 rows → 25.
- Candidate ensemble paths in this report use the real filenames
  (`ensemble_add_equal_{oof,test}_probs.parquet`, `ensemble_add_weighted_{oof,test}_probs.parquet`).
- `ap_edge_score_only` is present for identity_swap (0.0031) and rescue_assist (0.1236) and blank
  for the other four classes — sentence corrected.
- identity_swap is described as **OVR-inseparable only** (the detector loses to the ensemble; the
  class is not declared unlearnable).
- `work/scripts/ovr_metrics.py` (an unreferenced earlier OVR draft that wrote conflicting paths)
  was removed.
- OVR determinism note added above (single corrected production run; CatBoost byte-identical
  across the pre-fix and post-fix runs).

### Determinism
The corrected OVR artifacts come from a **single production run** of the committed script
(`catboost_ovr.py`, wall ≈ 38 min); a second full run was started but aborted early on a
time-budget stop, before it wrote any artifact (verified: every run-1 artifact is intact and
unchanged). Determinism is supported structurally — every model and bootstrap is seed-pinned
(`SEED=20261210`, `random_seed=20261210`, `deterministic=True` where supported, fixed iteration
counts, no early stopping on outer folds), all consumed inputs are md5-verified, and the
committed CONFLEARN OOF parquet is self-consistent (macro-F1 recomputes to 0.3698 exactly from
its own `y`/`pred` columns). Independently, the **CatBoost + ensemble-add artifacts are
byte-identical to the earlier pre-fix production run** (md5-for-md5, checked in this fix), so
the CatBoost arm has a genuine two-run byte-identity proof; only the OVR arm rests on the single
corrected run, disclosed.

---

## C. E1–E10 audit

| rule | status | evidence / note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | all features from frozen FE1/C1 artifacts; no post-ping side-table values introduced |
| E2 nested cross-fitting | **PASS** | fixed iterations, no outer-fold early stopping; CatBoost *nested* pass and every OVR per-fold OOF fit re-derive their cleaning weights on folds ≠ k only; selection on nested OOF only |
| E3 pair-label discipline | **PASS** | partner labels never used; OVR targets are class labels only; per-ship OVR artifact carries no label/fold/pred column (validated) |
| E4 reproducibility | **PASS** | repo git-initialized; `.gitignore` covers raw data + large parquets (with tracked-metrics negations); code + report + metrics + manifest committed; **stray `-l` file removed** |
| E5 Kaggle privacy | **N/A — waived (W-CB-1)** | no Kaggle upload performed; no credentials touched; notebook-in-write-up deferred to Section 5 finalize; disclosed |
| E6 mask sentinels | **PASS** | heading=511, rot=−128, nav_status=15 masked in frozen FE1 build (inherited, verified) |
| E7 duplicate aggregates | **PASS** | (ship_id, ts) dedup inherited from frozen pipeline |
| E8 uniform/balanced weights | **PASS** | `bal_conflict`/`soft_conflict` weights only, re-derived per fold for every OOF fit (OVR arm fixed by OVR-FIX); rare classes protected at 1.0; global full-train weights only for the final full-train fits (disclosed); no empirical-prior weighting; no label smoothing |
| E9 no sample_submission/leaderboard | **PASS** | sample_submission never read; no leaderboard feedback; test labels never touched; submission unchanged |
| E10 audit + waivers | **PASS** | this section; waivers W-CB-1 and W-CB-2 |

**Waiver W-CB-1 (E5):** no Kaggle dataset/notebook created or uploaded in this task; nothing
external contacted; no token read, written, or logged.

**Waiver W-CB-2 (E10):** run 1's failed re-derivation created no committed label-derived
artifact (its outputs were discarded); it is disclosed here as a bug post-mortem only. Run 2's
manifest was regenerated by repair script rather than a full rerun, with input md5s re-verified
(zero mismatches) — disclosed as a save-stage repair, not a compute deviation. The OVR-FIX
rerun (a single corrected production run) supersedes the repaired OVR metrics; the
CatBoost/ensemble-add artifacts were regenerated in the same run and are byte-identical to the
pre-fix ones (a de-facto two-run determinism check for those arms).

---

## D. Deliverables

| path | content |
|---|---|
| `work/scripts/catboost_ovr.py` | pipeline (fixed alignment; deterministic; manifest bug fixed) |
| `work/reports/CATBOOST_OVR_report.md` | this report |
| `work/reports/catboost_metrics.csv` | OOF macro-F1/top-1 per model |
| `work/reports/catboost_fold_metrics.csv` | per-fold macro-F1/top-1 (incl. ensemble-add schemes) |
| `work/reports/catboost_per_class.csv` | per-class P/R/F1 |
| `work/reports/catboost_bootstrap.csv` | paired bootstrap CIs (multiclass) |
| `work/reports/ovr_metrics.csv` | OVR AP/PR per rare class |
| `work/reports/ovr_curves.csv` | OVR PR curves |
| `work/reports/ovr_bootstrap.csv` | paired bootstrap CIs (OVR AP) |
| `work/reports/catboost_cleaning_stats.csv` | per-fold flagged/protected/downweighted counts |
| `work/reports/ovr_bootstrap.csv` | paired AP Δ CIs (OVR per-fold weights) |
| `work/reports/catboost_manifest.csv` | md5 manifest of generated + tracked artifacts (log excluded) |
| `work/reports/catboost_ovr_output.txt` | OVR-FIX production run log (deterministic stdout) |
| `work/reports/catboost_oof_probs.parquet` | primary OOF, 25,000×22 (gitignored) |
| `work/reports/catboost_nested_oof_probs.parquet` | nested OOF, 25,000×22 (gitignored) |
| `work/reports/catboost_test_probs.parquet` | test probs, 15,000×20 (gitignored) |
| `work/reports/ensemble_add_equal_oof_probs.parquet` · `ensemble_add_equal_test_probs.parquet` · `ensemble_add_weighted_oof_probs.parquet` · `ensemble_add_weighted_test_probs.parquet` | candidate A/B parquets (gitignored) |
| `work/reports/ovr_ship_scores.parquet` | per-ship OVR scores, 65,000×9, label-free (gitignored) |
| `INDEX.md` | rows appended |
