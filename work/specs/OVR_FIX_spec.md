Task OVR-FIX — rerun OVR with per-fold OOF confident-learning weights

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2

The existing CATBOOST-OVR work is real (script, report, logs, metrics) but the OVR folds used
the global `soft_w_full` (line ~347: `w_bin = balanced_binary(...) * soft_w_full[trf]`), not the
per-fold re-derived `plan_k["soft_conflict"]`. The CatBoost nested pass is already correct;
CatBoost primary is a disclosed global-weight artifact. Fix OVR only.

DO:
1. In work/scripts/catboost_ovr.py, change the per-fold OVR weight to use the SAME fold-k plan
   as CatBoost nested: `w_bin = balanced_binary(ybin[trf]) * plan_k["soft_conflict"]` (the
   plan_k array is length len(trf), aligned with y[trf]). Leave the final full-train OVR fit on
   global soft_conflict weights (documented). Keep rare-row protection (weight 1.0).
2. Rerun the pipeline (or an OVR-only path) so OVR OOF scores and metrics are regenerated with
   per-fold weights. Update `ovr_metrics.csv`, `ovr_ship_scores.parquet`, any OVR bootstrap, and
   the report table. Do not change CatBoost results.
3. Update CATBOOST_OVR_report.md to state clearly:
   - CatBoost nested = per-fold OOF CL; CatBoost primary = global-weight disclosed artifact;
   - OVR = per-fold OOF CL (now fixed);
   - any changed AP/CI numbers, especially rescue_assist/identity_swap.
4. Two-run deterministic for OVR scores; record md5s. Commit code/report/metrics; no submission
   change; no data modification; no labels/test labels. Remove stray `-l` if present.
5. Do not touch PSEUDO/FE2/G8/Section5 files.

CONSTRAINTS: labels TRAIN-only; no test hand-labelling; no data file changes; keep git status
clean for the committed paths.

FINISH (exactly once): worker_done with the corrected OVR AP table and the CatBoost result
unchanged.
