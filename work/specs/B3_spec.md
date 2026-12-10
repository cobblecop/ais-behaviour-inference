Task B3 — Arabian Sea vs Bay of Bengal shift audit (original Workstream B)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md first.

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

TASK — LABEL-FREE domain-shift audit. Do NOT open train_labels.csv in this task.
Do NOT use sample_submission label values, leaderboard feedback, external AIS data or the token.

1. Build a per-ship DIAGNOSTIC feature table (no labels) for all three splits: train (AS,
   25k), unlabelled (BB, 25k) and test (BB, 15k). Use ping-derived summaries only: ping count
   (raw and deduplicated), track hours, sog mean/std/state shares, receiver T/S share, rssi
   mean/std, wind_speed, wave_height, current_speed, current_dir, depth_m, dist_shore_km,
   is_night share, nav_status sentinel rates, dt/gap summaries, draught, dims, firmware/ais_class/
   msg_type/destination diversity, plus registry vessel_type/flag priors from vessels.csv.
   All sentinels masked (E6); duplicates aggregated (E7). No side-table post-track values (E1).
2. Compare train (AS) vs BB (unlabelled+test) distribution-by-distribution: quantiles/means and
   a distribution-shift statistic (KS and/or PSI) per feature. Report the top shifted features
   with numbers. Explicitly separate "unlabelled" from "test" where useful, but do not treat
   either as labelled.
3. Train a domain-adversarial discriminator (e.g. LightGBM, AS=0 / BB=1) on these label-free
   features with a held-out split; report AUC and top feature importances. This is DIAGNOSTIC
   ONLY — the discriminator must not be used as a model feature or for predictions.
4. From 2 and 3, produce a concrete feature-pruning / relativising recommendation: which raw
   features must be dropped (raw lat/lon, raw port/sector/zone IDs, raw weather) and which must
   be made sea-relative (per-domain z-scores / quantile ranks), and note that class-mix shift is
   unmeasurable without BB labels (do not infer class priors from test predictions or leaderboard).
5. Provide inputs to Workstream C validation design: which environmental/geographic clustering
   variables should define spatial blocks, and which temporal holdout inside AS is most honest.

DELIVERABLES (all inside the repo)
- work/scripts/b3_domain_shift.py — reproducible, label-free audit script (use `uv run`).
- work/reports/b3_*_output.txt — raw tables/statistics/output.
- work/reports/B3_report.md — findings, shift ranking, adversarial AUC/importances, pruning
  recommendations, validation-design inputs, E1-E10 audit log, and explicit statement that no
  labels were read and all domain diagnostics are label-free.

FOLDED-IN BOOKKEEPING (three lines from the B2-WAIVER review — do these too)
- work/INDEX.md: add rows for work/specs/B2_WAIVER_spec.md, work/specs/B2_WAIVER_REVIEW_spec.md
  and work/reports/B2_WAIVER_report.md.
- work/INDEX.md: update the plan/A2-report status strings so the phase list includes
  B1 / B2 / B2-WAIVER / B3 (they currently stop at A3-UNBLOCK).
- work/audit/E10_waivers.md W4: clarify the "one-off with a standing rule attached" wording —
  the WAIVER itself is one-off; the STANDING RULE governs future disclosed byte-identical re-runs.
- Commit everything; wake files are gitignored so `git status --short` must stay clean.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics, no label-derived features, no hand-labeling
  test ships, no model trained on behaviour labels, no submission.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No external data, leaderboard or Kaggle token. Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B3 domain-shift audit complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B3_report.md" --environment local
Use --outcome failed only if you could not finish.
