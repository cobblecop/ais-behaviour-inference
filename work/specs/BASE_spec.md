Task BASE — Validated tabular baseline + first submission (original Section 4)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.

==================== MANDATORY SPEC BLOCK (verbatim, authoritative) ====================
NON-NEGOTIABLE ENFORCEMENT (violations stop the task and require a redo):
E1. As-of temporal joins: no post-ping/post-track side-table value may be used. port_calls
    filtered to departure < track_start (prefer arrival < track_start) and never overlapping
    the track; licences require valid_from <= ping_date <= valid_to plus sector+gear match at
    each ping; registry_history date < date(track_start) in UTC (strict; 84/21/24 excluded,
    2/0/0 same-day + 82/21/24 later-day); destination as-of each ping, never backfilled.
E2. Nested cross-fitting: outer StratifiedGroupKFold (groups = encounter pairs/components,
    capped size, stratified by label); inner K-1 folds fit EVERY label-derived artifact
    (cleaner, noise matrix, weights, OOF meta-features, AS z-scores, thresholds/multipliers,
    priors). A row's own fold never contributes to what predicts that row; final model
    cross-fitted again after cleaning. No public-leaderboard tuning.
E3. Pair-label discipline: partner pings/registry only, NEVER partner labels; pair labels are
    targets only; reciprocity from predicted probabilities only; encounter pairs stay in one
    fold; log the grouping used and cap giant components (fall back to pair-level grouping).
E4. Reproducibility: git init in THIS workspace, .gitignore raw data, commit code + uv.lock +
    private Kaggle notebook + plan; remove stray `-l`; pin env in this workspace.
E5. Kaggle: dataset and notebook PRIVATE, only provided data uploaded, no external AIS data,
    no AIS-pretrained weights (generic pretrained libs OK), notebook in the write-up, token
    never in chat/repo/logs/specs.
E6. Mask sentinels heading=511, rot=-128, nav_status=15 before kinematics.
E7. Aggregate (ship_id, ts) duplicates ~0.99%; do not let them inflate coverage/ping-rate.
E8. Uniform/balanced weights + per-class thresholds; no empirical-prior weighting; no
    label smoothing that flattens rare classes; binary detectors for rare classes.
E9. Never use sample_submission labels (all cargo_transit placeholders) or leaderboard
    feedback as signal. Final file: exactly 15,000 rows, columns id,label, exact 18 spellings.
E10. Record an E1-E10 audit in your report; any deviation needs a written waiver. Re-running an
    already-committed diagnostic solely for a byte-identical reproducibility check is permitted
    if disclosed (see E10 W4); it is not a precedent for ad-hoc label reads, and any new label
    analysis still needs fresh explicit authorization and must create no new label-derived artifact.
=======================================================================================

TASK — first validated baseline model and submission.

1. Inputs: `work/features/fe1_base.parquet` (KEEP only) plus `work/features/fe1_raw_components.parquet`
   for RELATIVISE features. Use `fold_relativise()` from `work/scripts/fe1_featurize.py`
   (AS stats fitted on the training folds only; BB stats from the label-free unlabelled+test
   pool; output [0,1]). NEVER use DROP features. Owner-guarded ships already have NaN owner
   features + `owner_feat_available`; keep the flag, do not impute.
2. Folds: consume `work/reports/c1_folds_primary.csv` exactly (5 folds; no random split).
   Join `work/reports/c1_owner_fold_guard.csv` only for the owner-feature policy (already
   reflected in FE1).
3. Train a fast tabular baseline:
   - LightGBM multiclass, SEED=20261210, deterministic=True, force_row_wise=True, fixed n_jobs,
     class-balanced sample weights (E8).
   - Optionally add a second family (CatBoost or XGBoost) trained identically for diversity;
     report both, choose the baseline on standard OOF macro-F1 only.
   - No threshold tuning or per-class multipliers in this task (that is Section 5 later);
     predict argmax. Report per-class F1/precision/recall and the confusion matrix.
4. Produce OOF predictions for all 25,000 train ships (each from the model that excluded its
   fold) and standard OOF macro-F1. Run the C3 harness metrics alongside (standard + clean
   subset diagnostic only; do not select on the clean subset).
5. Fit the final baseline on all 25,000 train ships (SEED=20261210) and predict the 15,000 test
   ships. Write `outputs/submission.csv` with exactly `id,label`, all 15,000 test ids, labels
   from the 18 allowed spellings. Use `sample_submission.csv` for IDs only (`usecols=['id']`),
   never its placeholder labels. Validate row count, id coverage, label set, no NaNs.
6. Deliverables: `work/scripts/baseline_model.py`, OOF/test probability artifacts under
   `work/features/` or `work/reports/` (documented, not label-leaking), raw metric output,
   `work/reports/BASELINE_report.md` (OOF macro-F1, per-class table, confusion matrix, feature
   list/counts, fold audit, E1-E10 audit, submission validation), and `outputs/submission.csv`.
7. Fold in the three FE1 text nits: INDEX.md:180 and FE1_FIX_report.md:13 `24.5%` -> `24.0%`
   (or mark pre-masking); reword FE1_FIX_report §4 "as it stood at 4a38ec4" to match the
   current block; add a direct total-NaN assertion (134) in the FE1 validation check.
8. Determinism: two consecutive baseline runs byte-identical for OOF/test predictions and
   submission (given the same seed). Commit code/report/artifacts; wake files gitignored;
   `git status --short` empty. `outputs/submission.csv` may be committed or gitignored per the
   existing policy — state which.

STRICT CONSTRAINTS
- Labels are TRAIN-only for supervised training/evaluation. No label-derived features; no
  sample_submission label values; no leaderboard; no external data; no Kaggle token.
- No test hand-labelling. Do NOT modify any *.parquet/*.csv data file; MD5s must match A1.
- No submission from any model trained on test labels (none exist) or leaderboard feedback.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "Baseline model + submission complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/BASELINE_report.md" --environment local
Use --outcome failed only if you could not finish.
