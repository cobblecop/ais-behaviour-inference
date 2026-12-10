Task C1-FINAL — close the remaining C1-FIX review items

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative block and seed policy: work/docs/MANDATORY_SPEC_BLOCK.md.

PROJECT SEED POLICY (binding): SEED=20261210 for every split, model, resampling and bootstrap
(numpy, sklearn, LightGBM, XGBoost, CatBoost, torch). Never 42 or any other seed.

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

WHAT TO FIX

1. B3_report §3 (review W1): replace the CURRENT-methodology sentence
   `random_state=42, deterministic=True, force_row_wise=True` with
   `random_state=20261210, deterministic=True, force_row_wise=True` (and the CV seed to 20261210).
   Keep the top historical-seed note for old outputs only; this is a current-code description.
2. INDEX (review W2): add the work/specs/C1_FIX_REVIEW_spec.md row (and the new C1-FINAL rows
   when done).
3. MANDATORY_SPEC_BLOCK (review N2): add a binding owner-guard line so every downstream spec
   inherits it, e.g.: "E2 owner guard: ships in work/reports/c1_owner_fold_guard.csv (182
   multi-fold owners) MUST NOT use owner-derived features unless a forced-owner fold variant is
   used and compared." Keep the existing plan/C1 report policy consistent.
4. Owner-guard impact + forced-owner variant (review N2): in C1_report and the plan, state that
   the guard covers 15,605 / 25,000 train ships (62.4%) and quantify the impact on owner-feature
   usability. Then build a sensitivity variant `c1_folds_primary_forcedowner.csv` (label-free;
   ship_id/fold/split_type) that forces all owner-mates into one fold (encounter groups plus
   owner links, no 100-ship cap on owner merges) using SEED=20261210, and report its component
   sizes, per-fold class counts, and whether any fold/class becomes unsafe. Keep the validated
   primary folds unchanged; document which variant E2 should use if owner features matter.
5. starter_notebook.ipynb (review N1): add a clear top note that it is PROVIDED challenge
   boilerplate, is not project pipeline code, and its `random_state=0` is not to be reused; the
   project seed is 20261210. Do not otherwise change its behavior.
6. a2_part5b_adv.py (review N3): replace the hard-coded relative output path with a `ROOT`-based
   path like the other scripts; re-run and confirm the output is unchanged/byte-identical.
7. Determinism: two consecutive runs of the fold script (including the forced-owner variant) and
   the a2 script byte-identical.
8. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- Labels remain TRAIN-only for fold stratification (W-C1-1); no label column in any fold/guard
  file; no label-derived feature/model/test path; do not import the diagnostic label-tagged
  episode file.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No external data, leaderboard or Kaggle token. No model training and no submission.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "C1-FINAL complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C1_FINAL_report.md" --environment local
Use --outcome failed only if you could not finish.
