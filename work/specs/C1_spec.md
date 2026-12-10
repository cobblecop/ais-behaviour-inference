Task C1 — Spatial / environmental out-of-distribution CV design (original Workstream C)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md first.

PROJECT SEED POLICY (binding): the ONE project seed is SEED=20261210. Use it for every split,
model, resampling and bootstrap (numpy, sklearn, LightGBM, XGBoost, CatBoost, torch). Never use
42 or any other seed. Record SEED=20261210 in work/docs/MANDATORY_SPEC_BLOCK.md and
work/docs/DARKFLEET_PLAN_v2.md as part of this task.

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

TASK — build the reusable CV fold assignment. Labels may be used ONLY to stratify fold
assignment on TRAIN ships; no label statistic may be exported or used as a feature.

1. Inputs: work/reports/b4_episodes_full.csv (LABEL-FREE reusable encounter table only — never
   the diagnostic label file), label-free per-ship features (recompute lightweight summaries
   from pings if needed; do not import B3/B2 diagnostic label tables), vessels.csv (owner_id),
   train_labels.csv (ONLY to stratify the train folds; record a W-C1-1 waiver).
2. Encounter groups: build an undirected graph over train ships from the label-free episodes
   (edges at <=1 km and duration >=10 min; optionally <=5 km as a sensitivity variant). Take
   connected components. Cap component size (e.g. 100): if a component exceeds the cap, fall back
   to pair-level grouping for that component so no fold is swallowed. Keep every encountered pair
   in the same fold. Log the grouping used and the component-size distribution.
3. Owner grouping: additionally link ships sharing owner_id when doing so keeps components under
   the cap; otherwise document that owner grouping was not applied for the oversized component.
   (Owner_id is registry metadata, not a label.)
4. Primary outer CV: sklearn StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261210) with
   y = train label (for stratification only) and groups = encounter/owner component id. Do NOT use
   a random split. Audit per-fold class counts; if any rare class has <8 per fold, report and
   switch to 3 folds or repeated StratifiedGroupKFold (log which).
5. Secondary OOD splits (for Workstream C):
   - Leave-one-region-out: cluster AS ships into geographic/environmental blocks using label-free
     variables (lat_mean/lon_mean used ONLY for fold assignment, plus depth/dist_shore/current_dir);
     emit 5 leave-one-cluster-out assignments.
   - Temporal holdout: train on AS before 2026-08-10, validate on 2026-08-10..2026-08-30.
6. Validation of the folds: verify no encounter pair is split across folds; report per-fold class
   counts and spatial/environmental balance; check no owner spans folds (or document exceptions);
   confirm the ship sets are a partition of the 25k train ships.
7. Deliverables: work/scripts/c1_make_folds.py (reusable, seeded, deterministic), fold assignment
   files under work/reports/ with ONLY ship_id + fold + split_type (NO label column), raw audit
   outputs, and work/reports/C1_report.md with the design, audit, rare-class fallback, and the
   label-use waiver. Downstream E2 must consume these folds, not make random ones.
8. Fold in the B4-FIX notes: correct B4_report §6 rescue partner counts to tug 9 on both sides;
   add B4_FIX_REVIEW_spec row to INDEX; note `*_quick.txt` are smoke artifacts; add the caveat
   that one representative per (ship,bucket) can miss the within-bucket closest approach; require
   A3/A4 to regenerate the label-free CSV and assert its header has no label columns.
9. Determinism: seeded splits, deterministic sorting; two runs byte-identical.
10. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- Labels are used ONLY to stratify fold assignment on train ships; no label statistic in any
  feature/model/prediction/test path; no test/unlabelled labels exist and none may be inferred.
- Do NOT import the diagnostic label-tagged episode file. Do NOT modify any *.parquet/*.csv data
  file; MD5s must match the A1 baseline. No external data, leaderboard or Kaggle token.
- No model training and no submission in C1; this is validation design only.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "C1 validation design complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C1_report.md" --environment local
Use --outcome failed only if you could not finish.
