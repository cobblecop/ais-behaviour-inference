Task B4 — Known pairwise-event verification (original Workstream B)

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

TASK — pairwise event verification. LABEL USE IS DIAGNOSTIC ONLY ON TRAIN PAIRS.

You MAY read train_labels.csv to identify which TRAIN ship pairs are known to share one of the
four pairwise labels: fuel_transfer, catch_transshipment, rescue_assist, identity_swap. You must NOT:
- compute any label statistic on unlabelled or test ships (no labels there);
- use label-derived thresholds, priors, pair labels or "true partner" flags as model features or
  in any prediction/test path;
- hand-label test ships or write a submission;
- use sample_submission label values, leaderboard feedback, external AIS data or the Kaggle token.
All label-based tables and thresholds are DIAGNOSTIC ONLY; any production threshold must be
refit per fold under E2. Record a W-style waiver for this diagnostic label use.

WHAT TO DO
1. Build a LABEL-FREE encounter detector over train pings: time-bucket + spatial index (DuckDB
   grid/geohash self-join or scipy cKDTree per bucket), reconstruct encounter episodes between
   ship pairs at distance thresholds (e.g. 5 / 1 / 0.5 / 0.2 km) and a minimum duration (e.g.
   10 min). Record per episode: min distance, median distance, duration, relative speed, COG
   alignment, shared-slow time, draught before/after and draught delta for both ships, partner
   vessel_type from vessels.csv, pre/post AIS gap, and (for identity_swap) the cross-track stitch
   score d(A_before,B_after)+d(B_before,A_after) vs self-continuation error plus reciprocal
   dim_bow/dim_stern/firmware/ais_class changes.
2. Join the known train label pairs (diagnostic only) and characterise each event class:
   - fuel_transfer: candidate partner types (tanker/bunker/cargo/fishing), offshore distance,
     slow-meeting duration, draught change direction/magnitude.
   - catch_transshipment: fishing + reefer/cargo offshore, slow meeting, catch offload signature.
   - rescue_assist: one ship drifting / nav_status=2 / low sog before the encounter, partner
     arrives, matched motion and COG toward port afterward, tug partner frequency.
   - identity_swap: cross-track stitch recovery rate over the known pairs, reciprocal
     transponder-geometry swap rate, and how the discontinuity manifests.
3. Quantify detector precision/recall against the known pairs: how many label-free encounters
   exist, how many are labelled events, and the implied false-positive burden. Report the metric
   distributions (percentiles) that best separate the four event classes from ordinary crossings.
4. Deliver concrete, label-free detection recipes/thresholds for downstream E3/E4 feature work,
   clearly marked DIAGNOSTIC; state that production thresholds must be refit per fold under E2
   and that reciprocity at inference comes only from predicted probabilities (E3).
5. Report the label-noise caveat: known pairs are from noisy reports, so misses may be label noise.

DELIVERABLES (all inside the repo)
- work/scripts/b4_pair_events.py — reproducible encounter + verification script (use `uv run`).
- work/reports/b4_*_output.txt — raw episode tables/statistics.
- work/reports/B4_report.md — detection recipes, precision/recall vs known pairs, per-class
  metric percentiles, label-noise caveat, E1-E10 audit, and explicit diagnostic-only label-use
  waiver.

FOLDED-IN BOOKKEEPING (five lines from the B3-FIX review — do these too)
- B3 report reconciliation table: remove `n_dedup` from the "B3-added" list (A2 already had it);
  list `dt_med/p90/p99/max`, `gap_gt1h/6h` (and raw lat/lon for the all-features variant).
- work/INDEX.md: add a row for work/specs/B3_FIX_REVIEW_spec.md.
- B3 report E6 note: the masked heading_v/rot_v/nav_v columns are prepared for E6 but enter no
  B3 statistic (sentinel shares count raw sentinel values directly) — state this, or remove them.
- Move `flag_code` out of the numeric "keep as-is" list into a "categorical only" bullet.
- Clarify that A2's median-dt figures came from per-ship duration/count, not a true per-ping median.
- Commit everything; wake files are gitignored so `git status --short` must stay clean.

STRICT CONSTRAINTS
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- Do NOT train a behaviour model or write production features; this is diagnostic verification.
- No external data, leaderboard or Kaggle token. Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B4 pairwise-event verification complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B4_report.md" --environment local
Use --outcome failed only if you could not finish.
