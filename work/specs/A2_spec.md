> **SUPERSEDED — use `work/docs/MANDATORY_SPEC_BLOCK.md` (strict UTC rule, 84/21/24).** This spec predates the strict `registry_history.date < date(track_start)` UTC boundary and may mention the looser `date < track_start` rule. Do not implement from this file; follow the mandatory block.

Task A2 — EDA & leakage-safe foundation checks (patched plan v2)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Python: /home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python
Read the authoritative plan first: work/docs/DARKFLEET_PLAN_v2.md

==================== MANDATORY SPEC BLOCK (verbatim) ====================
NON-NEGOTIABLE ENFORCEMENT (violations stop the task and require a redo):
E1. As-of temporal joins: no post-ping/post-track side-table value may be used. port_calls
    filtered to departure < track_start (prefer arrival < track_start) and never overlapping
    the track; licences require valid_from <= ping_date <= valid_to plus sector+gear match at
    each ping; registry_history date < track_start; destination as-of each ping, never backfilled.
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
E10. Record an E1-E10 audit in your report; any deviation needs a written waiver.

Data facts: train 25k AS / unlabelled 25k BB / test 15k BB, pairwise-disjoint ship IDs;
pings 4,538,039 / 3,171,783 / 1,898,423; ts is Unix seconds; 18 labels with identity_swap=78,
rescue_assist=97; registry vessel_type is corrupted by design (use as weak feature only).

CV ANSWER: prefer StratifiedGroupKFold over plain GroupKFold (macro-F1 with 78/97-sample
classes; plain grouping leaves unstable rare-class fold counts). Audit per-fold class counts;
if a class has <8 per fold, use 3 folds or repeated stratified group CV; add leave-one-region-out
and a temporal holdout (last 3 weeks AS) plus adversarial validation.
========================================================================

WHAT TO DO (read-only EDA + report; no model code, no features, no submission)

1. Static-table key/schema audit: for vessels.csv, registry_history.csv, port_calls.csv,
   licences.csv, ports.csv, protected_zones.csv, sectors.csv print row counts, columns, dtypes,
   key columns, and ship_id coverage for train/unlabelled/test (use only the ID lists, never
   train_labels.csv). Confirm all test ships are in vessels.csv and the 3 ship sets are disjoint.
2. Timestamp audit: from a targeted column read of pings (ship_id, ts only), confirm ts is Unix
   seconds and print per-split min/max ts and per-ship track duration distribution (summary).
3. Ping quality: per split compute missing-value counts per column, sentinel rates for
   heading=511, rot=-128, nav_status=15, and exact (ship_id,ts) duplicate rate. Report numbers;
   do not build features from them.
4. As-of violation audit (E1): compute, per split, how many port_calls have departure >= track
   start or overlap the track, how many licences have valid_from after the ship's track start,
   and how many registry_history dates fall on/after track start. Report counts as evidence for
   why E1 filters are mandatory. Do NOT use any of those post-track rows in any computed feature.
5. Domain-shift audit using FEATURES ONLY (no labels): compare train (AS) vs unlabelled+test
   (BB) on receiver T/S share, rssi, wind_speed, wave_height, current_speed, dist_shore_km,
   depth_m, ping rate, track duration, and vessel_type/flag priors. Output a compact table of
   means/quantiles. Do NOT use test labels (none exist), sample_submission placeholders, or any
   leaderboard feedback.
6. E4 hygiene (explicitly approved): write a .gitignore that excludes raw *.parquet and *.csv
   from git; verify the stray file `-l` is 0 bytes and remove it if so (report before/after).
   Do NOT git commit yet and do NOT modify any data file.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; do NOT compute any label statistic; do NOT join labels to anything.
- Do NOT modify/move/rename/delete any *.parquet or *.csv. Data is read-only; keep A1's md5 baseline.
- Do NOT write model code, feature code, notebooks or submission files.
- Do NOT use external data, look up answers, or use leaderboard feedback. Token: never handle it.

DELIVERABLE
Write work/reports/A2_report.md with all tables/counts, the E1-E10 audit log, and git status.
Finish with exactly one worker_done:
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "A2 EDA + leakage-safe foundation complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path work/reports/A2_report.md --environment local
Use --outcome failed only if you could not finish. A failed command is a valid result to report.
