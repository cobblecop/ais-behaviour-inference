Task ENSEMBLE — consolidate the 3-member ensemble and test edge-score fusion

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
    if disclosed (see E10 W4); it is not an ad-hoc label-read precedent; new label analysis needs
    fresh authorization and must create no new label-derived artifact.
=======================================================================================

TASK — freeze the best ensemble for Section 5. Labels are TRAIN-only targets/evaluation.

1. Load the existing baseline OOF/test probabilities for LGBM-A, LGBM-B and XGBoost (from
   work/reports/baseline_oof_probs.parquet / baseline_test_probs.parquet or the pairwise artifacts;
   document the exact paths and hashes). Confirm the reference: ensemble soft-vote OOF macro-F1
   0.3379, LGBM-A 0.3294.
2. Evaluate robust ensemble combinations on the exact C1 primary folds:
   - soft-vote mean probabilities;
   - rank average;
   - logit average;
   - nested weighted average (fit weights on inner folds only; evaluate on the held-out fold;
     NEVER tune on the whole OOF).
   Report OOF macro-F1, top-1, per-class and per-fold; choose the most robust (not the most
   overfit) ensemble. Use a paired bootstrap (1,000, seed 20261210) vs LGBM-A.
3. Test edge-score fusion at the ensemble level:
   - Load work/features/pairwise_ship_scores.parquet (fuel_transfer / catch_transshipment
     `{cls}_max`/`sum`; ignore all-NaN identity_swap; rescue_assist only as a weak tie-breaker).
   - Drop `split`, `score_source`, `domain` keys before use.
   - Compare: ensemble probs only vs ensemble probs + FT/CT edge scores via a small nested
     stacker (e.g. multinomial logistic on [ensemble logits, FT/CT scores]) or a late-fusion
     calibration. Nested CV only; no target leakage; edge scores are model predictions, not labels.
   - Report whether edge scores improve macro-F1 (and FT/CT per-class) with bootstrap CIs.
4. Freeze the chosen ensemble: save OOF probabilities (25,000×18) and test probabilities
   (15,000×18) with ship_id/fold metadata in gitignored parquet, plus a small tracked manifest
   with hashes. This becomes the Section 5 base; do NOT tune thresholds/multipliers here.
5. Fold in PAIRWISE review items: record two-run md5 evidence; document that split/score_source/
   domain must be dropped; document the RELATIVISE NaN→0.0 convention; optionally drop all-NaN
   identity_swap columns.
6. Deliverables: work/scripts/ensemble_consolidate.py, metrics CSVs, work/reports/ENSEMBLE_report.md
   (combination table, edge-fusion result, bootstrap, chosen ensemble, E1-E10 audit, artifact
   hashes), INDEX rows. Two-run deterministic; commit code/report/small metrics; no submission
   change; no test labels.

STRICT CONSTRAINTS
- Labels TRAIN-only; no label-derived features; edge scores are predictions; no test hand-labelling;
  no sample_submission/leaderboard/external/token; no data file modification.
- Do not use Group 8 raw embeddings or DROP features.

FINISH (exactly once): worker_done with chosen ensemble, OOF macro-F1, edge-fusion delta, and
artifact paths/hashes.
