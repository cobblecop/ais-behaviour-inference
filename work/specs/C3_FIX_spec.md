Task C3-FIX — single-seed ensemble and categorical disclosure

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0/SEED+1.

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

WHAT TO FIX (labels remain TRAIN-only for targets/evaluation; no new label analysis)

1. Single project seed (review W1): replace `SEED + 1` (20261211) in
   work/scripts/c3_noisy_eval.py line ~243 with `SEED` (20261210). Get ensemble diversity from
   explicit hyperparameters (e.g. num_leaves/learning_rate/feature_fraction/subsample) instead
   of changing the seed. Correct the report's "SEED=20261210 everywhere" claim and regenerate
   the OOF metrics/outputs; two consecutive runs must be byte-identical.
2. XGBoost categorical handling (review N1): either encode `flag_code`/`vessel_type_code` for
   XGBoost (e.g. category dtype with enable_categorical=True, or a deterministic one-hot) so
   it uses all 36 features, or explicitly disclose in the report that the XGBoost member uses
   34 of 36 features and why. If you change the feature matrix, regenerate the metrics.
3. Keep the clean-subset diagnostic-only discipline unchanged: selection on standard OOF
   macro-F1 only; clean subset never used for tuning/training/weights/thresholds.
4. Update work/reports/C3_report.md with the regenerated numbers and the categorical decision;
   add C3-FIX spec/report rows to work/INDEX.md.
5. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- Labels are train-only targets/evaluation (W-C3-1); no label-derived features/model inputs;
  no test hand-labelling; no sample_submission label values; no leaderboard; no external data;
  no Kaggle token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No submission. Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "C3-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C3_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
