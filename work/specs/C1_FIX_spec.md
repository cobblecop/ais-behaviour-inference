Task C1-FIX — seed policy closure, owner guard, circular region features, INDEX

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

1. Owner leakage guard (review W2): emit a tracked, label-free
   `work/reports/c1_owner_fold_guard.csv` listing the 182 owner_ids whose ships span >1 fold
   (ship_id, owner_id, fold) and add a binding E2 note in work/docs/DARKFLEET_PLAN_v2.md and
   C1_report: owner-derived features (owner fleet size, owner mean registry changes, owner type
   entropy, shell-owner flags, etc.) MUST NOT be used for ships in those 182 owners, or E2 must
   run an alternative fold variant that forces all owner-mates into one fold (larger component)
   and compare. State the chosen policy explicitly. Keep the existing validated folds unchanged.
2. Seed policy closure (review W1): replace all active `random_state=42` / `seed=42` in
   work/scripts/b3_domain_shift.py with SEED=20261210, re-run it, and regenerate
   work/reports/b3_*_output.txt and the B3_report numbers (two runs byte-identical). Update
   work/scripts/a2_part5b_adv.py `random_state=0` to 20261210 (it is a label-free A2 diagnostic;
   re-run if cheap, otherwise mark its saved output as historical seed 0). Add a one-line
   "historical outputs used seed 42/0, superseded by project seed 20261210" note to the
   affected historical reports/specs (B3_FIX_report, B3_report, B3_FIX_spec, B3_FIX_REVIEW_spec)
   rather than leaving ambiguous current-looking 42 mentions.
3. Circular current direction (review W3): in c1_make_folds.py region clustering, replace the
   linear `curdir_mean` with circular features `cur_dir_sin = mean(sin(rad(cur_dir)))` and
   `cur_dir_cos = mean(cos(rad(cur_dir)))` (or a proper circular mean), then regenerate the
   region fold file. Verify the primary folds are unchanged and the region/temporal files are
   still label-free and deterministic.
4. INDEX (review W4): add rows for work/specs/C1_spec.md, C1_REVIEW_spec.md,
   work/reports/C1_report.md, work/scripts/c1_make_folds.py, work/reports/c1_output.txt, the
   three fold CSVs (tracked label-free deliverables), and the new C1-FIX artifacts.
5. W-C1-1 note: state explicitly that the per-fold class-count table is an audit-only label
   statistic, not a fold file or feature path. Add the temporal-straddle caveat (midpoint
   assignment) and the region/temporal OOD stress-test note (they intentionally split some
   encounter pairs).
6. Determinism: two consecutive runs of c1_make_folds.py and b3_domain_shift.py byte-identical.
7. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- Labels remain train-only; in C1 they are used only to stratify folds (W-C1-1); no label column
  in any fold/guard file; no label-derived feature/model/test path.
- Do NOT import the diagnostic label-tagged episode file. Do NOT modify any *.parquet/*.csv data
  file; MD5s must match the A1 baseline. No external data, leaderboard or Kaggle token.
- No model training and no submission.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "C1-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C1_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
