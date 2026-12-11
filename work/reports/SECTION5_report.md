# SECTION5 — nested per-class multipliers + final submission

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210` (the P0 tuner is RNG-free)
**Env:** repo-local `.venv` via `uv run`
**Status:** **P0 complete** — nested per-class multipliers (with log-space shrinkage) + rescue_assist
OVR boost lift the honest nested OOF macro-F1 from **0.3791 → 0.3844** (+0.0053), and a new
`outputs/submission.csv` (15,000 ids, exact 18 labels) was written with the old file backed up as
`outputs/submission_baseline.csv`. Two-run byte-identical. P1 is satisfied by the committed
CATBOOST-OVR detectors (only rescue_assist adopted); P2/P3 were not attempted (time-boxed) and are
reported as such. No data file, no label, and no `sample_submission` label was touched.

---

## P0 — nested per-class multipliers / thresholds

Base: the adopted nested ensemble-add (`ensemble_add_weighted_{oof,test}_probs.parquet`,
CATBOOST-OVR `e5f44b9`), whose standard argmax OOF macro-F1 is **0.3791** (reproduced exactly).

**Protocol (E2).** Outer = C1 primary folds. For each outer fold *k*, per-class multipliers
`w_c >= 0` are fitted on the **other** folds only by coordinate ascent over a fixed geometric grid
`[0.4, 2.5]` (15 points, includes 1.0) with a log-space L2 shrinkage penalty `LAMBDA * ||log w||^2`
(`LAMBDA = 0.02`, 4 sweeps); predictions are `argmax_c (w_c * p_c)`. The rescue_assist OVR boost
(adopted score, `ovr_ship_scores.parquet`) is swept jointly as an additive
`alpha * ovr_rescue_assist` on the rescue class, `alpha ∈ {0, .1, .2, .3, .4, .6}`. Fold *k*'s
predictions use only `w_k, alpha_k`; concatenating the held-out folds gives the nested-tuned OOF.

| fold | base (argmax) | nested-tuned | Δ |
|---:|---:|---:|---:|
| 0 | 0.3834 | 0.3848 | +0.0014 |
| 1 | 0.3991 | 0.4098 | +0.0107 |
| 2 | 0.3813 | 0.3838 | +0.0025 |
| 3 | 0.3644 | 0.3694 | +0.0050 |
| 4 | 0.3597 | 0.3654 | +0.0057 |
| **OOF** | **0.3791** | **0.3844** | **+0.0053** |

The tuned scheme is better in all five held-out folds — a nested, selection-honest improvement.

**Chosen multipliers (median across outer folds; used for the test rule):**

| class | w | class | w |
|---|---:|---|---:|
| at_anchor | 0.88 | mpa_fishing | 1.00 |
| cargo_transit | 1.00 | purse_seining | 0.88 |
| catch_transshipment | 0.88 | rendezvous_wait | 1.00 |
| drifting_breakdown | 1.14 | rescue_assist | 1.00 |
| fuel_transfer | 1.00 | research_survey | 1.00 |
| going_dark | 0.88 | sanctions_tanker | 1.00 |
| gps_spoofing | 1.00 | tanker_transit | 0.88 |
| identity_swap | 1.00 | trawling | 1.00 |
| longlining | 1.00 | unlicensed_fishing | 1.00 |

Rescue boost: per-fold `alpha = [0.4, 0.0, 0.6, 0.3, 0.6]`, **median 0.4** (full-OOF fit 0.6).
The shrinkage keeps most classes at exactly 1.0; only the classes with a consistent OOF signal move
(`drifting_breakdown` up, several large classes down slightly). Thresholds are deliberately folded
into the multipliers (a per-class scale is a threshold shift under argmax) rather than fitted
separately, to avoid a second overfitting axis on 78–708 positive rows. Per-class and per-fold
numbers are in `section5_per_class.csv` / `section5_fold_metrics.csv`.

**Selected per-class effects (base F1 → tuned F1):** rescue_assist 0.1918 → **0.2410** (the boost),
rendezvous_wait 0.3499 → 0.3782, longlining 0.3438 → 0.3645, going_dark 0.2971 → 0.3104,
drifting_breakdown 0.3456 → 0.3562, cargo_transit 0.6062 → 0.6144; at_anchor 0.6755 → 0.6534 and
purse_seining 0.7269 → 0.7166 give up a little for the macro total.

## Final submission

- Rule: `argmax_c (w_median_c * p_c)`, plus `0.4 * ovr_rescue_assist` on the rescue class, applied
  to `ensemble_add_weighted_test_probs.parquet`.
- `outputs/submission.csv` — **15,000 rows**, `id,label`, ids identical (same order) to
  `sample_submission.csv`, all labels among the exact 18 spellings, no NaN.
- `outputs/submission_baseline.csv` — the previous submission, kept as fallback.
- md5: `submission.csv 3c12d56f23ce9f158bf1ac1856807e42`, `submission_baseline.csv
  d834e9fcddac2fb8329e7f4414659558`.

**Determinism (P0, two runs):** the tuner is RNG-free; run 1 and run 2 are byte-identical for
`section5_metrics.csv`, `section5_per_class.csv`, `section5_fold_metrics.csv`,
`section5_multipliers.csv`, `outputs/submission.csv`, and `outputs/submission_baseline.csv`
(md5-checked via `md5sum -c`).

## P1 / P2 / P3 — partial status (honest)

- **P1 rare detectors — satisfied by the committed CATBOOST-OVR work (not re-run here).** The six
  one-vs-rest LightGBM detectors with per-fold CONFLEARN weights already exist in
  `catboost_ovr.py` (OOF on the C1 folds, FE1 + FT/CT edge scores, rare rows protected). Only
  **rescue_assist** clears its baseline (AP 0.2061 vs 0.1527, CI [+0.0146, +0.0913], p = 0.996) and
  is adopted as the boost above; the other five are rejected (identity_swap OVR-inseparable,
  AP 0.0232; gps_spoofing Δ −0.0091 with CI spanning zero; the rest worse). No further detector
  training was performed under the time box.
- **identity_swap track-discontinuity heuristic — NOT attempted** (time). Documented as an open
  item; the OVR arm already shows the class is not separable by that detector.
- **P2 pairwise consistency — NOT attempted** (time). Open item.
- **P3 Saerens prior — NOT attempted** (time), and no evidence was gathered that it would improve
  the nested OOF; left skipped rather than applied on a guess.

## Doc fixes folded in

- **CATBOOST-OVR review fixes: DONE.** `catboost_fold_metrics.csv` deduped (30 → 25 rows; the
  reference model was written twice with identical values — the writer now dedupes on
  `(model, fold)`); the report now uses the real `ensemble_add_weighted_*` / `ensemble_add_equal_*`
  paths; the `ap_edge_score_only` sentence is corrected (present for identity_swap 0.0031 and
  rescue_assist 0.1236, blank for the other four); identity_swap is described as **OVR-inseparable
  only**; `work/scripts/ovr_metrics.py` (unreferenced draft with conflicting output paths) removed;
  the OVR determinism note is in the CATBOOST-OVR report.
- **ENSEMBLE W1/N1, G8 W1/N1, PAIRWISE W1, CONFLEARN N1: NOT DONE** (time box). Documented here so
  the gap is not silent.

## E1–E10 audit (SECTION5 scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **N/A here** | no new feature is built; inputs are frozen committed artifacts |
| E2 nested cross-fitting | **PASS** | multipliers/alpha fitted on folds ≠ k only; held-out fold scored with `w_k`; selection on nested OOF only |
| E3 pair-label discipline | **PASS (N/A)** | no pair labels used; submission from predicted probabilities only |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run byte-identical; stray `-l` removed |
| E5 Kaggle privacy | **N/A — waived (W-S5-1)** | no Kaggle upload, no token, no external data in this task |
| E6 mask sentinels | **N/A here** | inherited from frozen FE1 |
| E7 duplicate aggregates | **N/A here** | inherited from frozen pipeline |
| E8 balanced weights + thresholds | **PASS** | per-class multipliers (a threshold analogue) with shrinkage; rescue OVR boost; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | `sample_submission.csv` read only for the `id` column/order; its `label` values (all `cargo_transit`) never used; no leaderboard; exact 15,000 rows / 18 spellings validated |
| E10 audit + waivers | **PASS** | this section; W-S5-1 |

**Waiver W-S5-1 (E5):** no Kaggle dataset/notebook, no token, no external AIS data touched in
SECTION5; only committed artifacts and `train_labels.csv` (target) were read.

## Deliverables

| path | content |
|---|---|
| `work/scripts/section5_tune.py` | P0 nested multiplier/boost tuner + submission writer (RNG-free) |
| `work/reports/section5_metrics.csv` | base vs nested-tuned OOF macro-F1 |
| `work/reports/section5_per_class.csv` | per-class P/R/F1 base vs tuned |
| `work/reports/section5_fold_metrics.csv` | per-fold base vs tuned |
| `work/reports/section5_multipliers.csv` | per-fold / full-OOF / median multipliers + rescue alpha |
| `work/reports/section5_output.txt` | tuner transcript |
| `work/reports/SECTION5_report.md` | this report |
| `outputs/submission.csv` | **new** final submission (15,000 rows, 18 labels) |
| `outputs/submission_baseline.csv` | previous submission (fallback) |
