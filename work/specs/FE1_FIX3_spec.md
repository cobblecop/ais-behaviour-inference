Task FE1-FIX3 — licence policy, licensed aggregation, superseded reports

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

1. W1 — all-off-grid licence policy: implement the documented rule. For a ship with NO in-grid
   licence row (all licence rows off-grid), mask the four DYNAMIC licence shares
   (`licence_cover_share`, `licence_expired_share`, `licence_other_sector_share`, and the
   related dynamic share) to NaN, while keeping `licence_has_any=1` and the STATIC counts
   (n_rows/n_sectors/n_gears) populated. This should affect the 126 all-off-grid ships (not
   only the 8 no-in-grid-ping ships). Update FE1_FIX2_report/FE1_report and INDEX text to match
   the implemented rule exactly; state the rationale.
2. W2 — licensed aggregation: the per-split INFO block currently computes oog/mean_cover over
   ALL ships while labelled licensed. Fix it to apply `g[h]` (licensed ships) and also report
   the all-ship values with explicit labels. Correct the reports with the licensed numbers
   (e.g. test licensed oog 1,545 / mean 0.776; train 2,681 / 0.731) and state that
   `licence_out_of_grid_share` is a ping-side spatial share (nonzero for unlicensed ships);
   consider NaN for it when `licence_has_any=0` or document the choice.
3. W3 — superseded report numbers: replace the stale blocks in FE1_report.md (~lines 230/239)
   and FE1_FIX_report.md (~lines 95/104) that still show `licensed ships = 27626`,
   `licence rows outside = 1664`, and 82.1%/24.3% with the FE1-FIX2/FIX3 output
   (27,664 licensed; 4,645 off-grid; 82.0%/24.5% or the final values), or clearly mark those
   blocks "superseded by FE1-FIX2/FIX3".
4. N1: correct the "14 production columns legitimately contain NaN" statement to the actual
   count (10 = 6 non-licence + 4 dynamic licence columns; static counts are filled 0).
5. N3: add a manifest note that `licence_n_sectors` counts off-grid REG[row,col] tokens as
   sectors under the static policy. N4: remove the dead `n_rec_ships` line.
6. Regenerate `fe1_base.parquet`, `fe1_raw_components.parquet`, `fe1_feature_manifest.csv`
   after the masking/aggregation change; two consecutive runs byte-identical; data MD5s must
   match the A1 baseline; commit clean.
7. Keep C2 gating, owner guard, Group 7 fold-aware transform, E6/E7 handling unchanged; no
   Groups 6/8. Add FE1-FIX3 spec/report rows to work/INDEX.md.

STRICT CONSTRAINTS
- NO labels; no train_labels.csv read; no label-derived features; no test hand-labelling;
  no sample_submission/leaderboard/external/token.
- Do NOT modify any *.parquet/*.csv data file.
- No model training and no submission. Keep artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE1-FIX3 complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE1_FIX3_report.md" --environment local
Use --outcome failed only if you could not finish.
