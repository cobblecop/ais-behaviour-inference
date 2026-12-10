Task C2 — Adversarial validation for feature pruning (original Workstream C)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md first.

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

TASK — LABEL-FREE adversarial validation and a concrete feature-pruning manifest.

Do NOT open train_labels.csv in this task. No label statistic, no label-derived artifact, no
behaviour model, no submission, no sample_submission label values, no leaderboard, no external
data, no Kaggle token.

1. Build a CANDIDATE per-ship feature matrix over all 65,000 ships (train AS + unlabelled BB +
   test BB), probe-style, covering both raw and sea-relative variants:
   - raw/leaky candidates: lat_mean, lon_mean, nearest_port_id (raw id), sector_id (raw id),
     in_mpa zone_id (raw id), wind_speed_mean, wave_height_mean, current_speed mean,
     track_start month/day, port_calls raw port ids.
   - relativised candidates: dist_to_nearest_port_km, dist_to_nearest_anchorage_km,
     dist_to_mpa_boundary_km, frac_in_mpa, depth mean/gradient, weather anomaly (per-sea
     z-score), current along/against COG, dist_shore, is_night share, track duration,
     ping rate, dedup counts.
   - static: length_m, gross_tonnage, year_built, has_imo, draught stats, vessel_type and flag
     (categorical; test whether they leak region).
   Use E1 as-of rules for port_calls and any side table; mask sentinels (E6); aggregate
   duplicates (E7). This is diagnostic; do not write production features.
2. Adversarial validation: target = domain (train AS=0, BB=1). Primary CV =
   StratifiedKFold(5, shuffle, random_state=20261210) (one row per ship, no group structure
   across rows) with a seeded deterministic LightGBM (random_state=20261210, deterministic=True,
   force_row_wise=True, fixed n_jobs). Report AUC mean ± spread and gain/permutation importances.
   Add a SENSITIVITY check with GroupKFold by owner_id (5 folds) to see whether owner identity
   inflates separability; document both. Do NOT use behaviour labels.
3. Produce a machine-readable manifest `work/reports/c2_feature_manifest.csv` with one row per
   candidate feature: feature, family (raw/relativised/static), adversarial importance, decision
   DROP / RELATIVISE / KEEP, and a one-line reason. Explicitly DROP raw lat/lon, raw port/sector/
   zone IDs, raw weather, and month/day as model inputs; mark the sea-relative replacements.
4. Re-run the adversarial model on the PRUNED+RELATIVISED set and report the residual AUC. The
   drop should be substantial; if it is not, diagnose which features still separate the seas.
5. Reconcile with B3's earlier domain audit (B3 reported geo-blind AUC 0.9996±0.0001): explain
   feature-set and aggregation differences, not contradictions.
6. Deliver work/scripts/c2_adversarial_validation.py, raw outputs under work/reports/,
   work/reports/C2_report.md (findings, manifest summary, residual AUC, E1-E10 audit, label-free
   statement), and add C2 artifacts to work/INDEX.md. Two consecutive runs must be byte-identical.

FOLDED-IN NOTES (two from the C1-FINAL2 review)
- work/specs/C1_FINAL2_REVIEW_spec.md: remove the hard-coded old `--from term_126612ac...` finish
  handle; say to use the terminal handle given in the dispatch/wake message (Orca reassigns
  handles). Same pattern for future review specs.
- work/reports/C1_FINAL2_report.md: drop or clarify the "stray `-l` removed" claim in its
  "Files changed" section (the file was already absent; that commit only widened `.gitignore`).
- Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- No labels of any kind; no *.parquet/*.csv data modification (MD5s must match A1 baseline).
- Adversarial model is diagnostic only; never a production feature or prediction.
- No external data, leaderboard or Kaggle token. No submission.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "C2 adversarial validation complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C2_report.md" --environment local
Use --outcome failed only if you could not finish.
