Task FE1-FIX — repair licence/sector features and validation (BLOCKER B1)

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

1. BLOCKER B1 — licence sector matching: `licence_features` compares an integer sector code
   (`row*7+col`) with the string `licences.sector_id`, so coverage/expired are all 0 and
   other-sector is 1 for all 27,664 licensed ships. Fix by assigning a canonical sector_id to
   each ping from `sectors.csv` bounding boxes (or by parsing/normalising the string ids), then
   join licences on ship_id + canonical sector_id + date. Regenerate all licence features.
2. Dialects / out-of-grid (W1/W3): normalise the `AS-{n}-{m}` / `BB-{n}-{m}` dash dialects and
   any other variants to the canonical `AS{n}-{m}` / `BB{n}-{m}` form (or parse to row/col), and
   add an explicit `OUT_OF_GRID` bucket for pings outside the sector grid (~19% train). Route
   out-of-grid pings to OUT_OF_GRID (unknown licence), NOT to "other sector". Update
   `n_sectors_visited`, `sector_entropy`, `gap_across_sector_n` to use OUT_OF_GRID or exclude
   those pings, consistently.
3. Gear limitation (W2): record an explicit E1/E10 waiver in the report and work/audit/
   E10_waivers.md: pings carry no active-gear field, so `licence_*` features are sector/date-
   only; `licence_n_gears` is a static licence attribute, not per-ping gear. State this clearly
   in FE1_report §3/§8.
4. Validation (W4): add licence distribution checks to the existing validation script:
   - for licensed ships, `licence_cover_share` is non-constant and not all zero;
   - `licence_expired_share` and `licence_other_sector_share` are not degenerate (not all 0/1);
   - per-split counts of licensed/covered/expired/other-sector/OUT_OF_GRID are printed and
     plausible; canonical sector id assignment is unique/consistent;
   - AST scan still proves no train_labels.csv read.
5. Regenerate `work/features/fe1_base.parquet`, `fe1_raw_components.parquet` and
   `fe1_feature_manifest.csv`; update FE1_report with corrected numbers; two consecutive runs
   byte-identical; MD5s must match the A1 baseline; commit clean.
6. Keep C2 gating, owner guard, Group 7 fold-aware transform, E6/E7 handling unchanged; do not
   add Group 6/8. Add FE1-FIX spec/report rows to work/INDEX.md.

STRICT CONSTRAINTS
- NO labels of any kind; no train_labels.csv read; no label-derived features; no test
  hand-labelling; no sample_submission label values; no leaderboard/external/token.
- Do NOT modify any *.parquet/*.csv data file.
- No model training and no submission. Keep artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE1-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE1_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
