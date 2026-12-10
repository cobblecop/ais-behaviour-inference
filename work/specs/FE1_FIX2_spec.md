Task FE1-FIX2 — sign-aware sector id parsing and licence reconciliation (BLOCKER B2)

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

WHAT TO FIX (LABEL-FREE; no train_labels.csv)

1. BLOCKER B2 — sign-aware sector parsing: `normalise_sector_id()` currently maps negative
   row/column ids to valid positive sectors. Replace it with an explicit signed parse, e.g.
   `^(AS|BB)(-?\d+)-(-?\d+)$` that handles `BB-1-0` (row -1, col 0), `BB0--1` (row 0, col -1),
   `BB-1--1` (row -1, col -1), and canonical `AS3-5`. Any negative row/col or row/col outside
   the sector grid MUST map to `OUT_OF_GRID`, never to a positive cell. Reconcile all 52,959
   licence rows into buckets: canonical in-grid, dash-dialect in-grid, negative/out-of-range
   (OUT_OF_GRID), and any unparsed; the buckets must sum to 52,959.
2. Reconcile counts (W1): the previous dialect table summed to 52,908; produce a complete
   bucket table summing to 52,959 and update FE1_FIX_report/FE1_report.
3. Validation (W2): add checks that
   - every licence row lands in exactly one bucket and buckets sum to 52,959;
   - negative/out-of-range components are rejected to OUT_OF_GRID (test the exact examples
     BB-1-0, BB0--1, BB-1--1, BB3--2);
   - the true off-grid count is reported (will exceed 1,664);
   - licence distributions remain non-degenerate and plausible.
4. `licence_has_any` policy (W3): clarify and implement one consistent rule for ships whose
   licences are all off-grid: either `licence_has_any=1` with NaN coverage and populated static
   counts, or `=0`/NaN; document the choice and ensure static counts (n_rows/n_sectors/n_gears)
   follow the same NaN policy.
5. Residual E7 note (N2): state explicitly that `ping_features` dt/gap features use raw ping
   rows, so the ~0.99% duplicate `ts` contribute dt=0; either aggregate duplicates for those
   features or keep the documented caveat.
6. Regenerate `work/features/fe1_base.parquet`, `fe1_raw_components.parquet`,
   `fe1_feature_manifest.csv`; update FE1_FIX_report with corrected counts; two consecutive runs
   byte-identical; data MD5s must match the A1 baseline; commit clean.
7. Keep C2 gating, owner guard, Group 7 fold-aware transform, E6/E7 handling unchanged; do not
   add Groups 6/8. Add FE1-FIX2 spec/report rows to work/INDEX.md.

STRICT CONSTRAINTS
- NO labels; no train_labels.csv read; no label-derived features; no test hand-labelling;
  no sample_submission/leaderboard/external/token.
- Do NOT modify any *.parquet/*.csv data file.
- No model training and no submission. Keep artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE1-FIX2 complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE1_FIX2_report.md" --environment local
Use --outcome failed only if you could not finish.
