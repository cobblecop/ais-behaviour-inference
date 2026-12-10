Task FE1 — Feature Engineering Phase 1: per-ship Groups 1–5 and 7 (original blueprint)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0/SEED+1.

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

TASK — build the production per-ship feature pipeline for original Feature Groups 1–5 and 7.
This is LABEL-FREE: do NOT open train_labels.csv. Group 6 (encounter graph) and Group 8
(learned representations) are separate subsequent tasks; do not implement them here.

Group 1 — Track hygiene, sampling, transponder/reporting telemetry:
  raw/dedup ping counts, duplicate fraction, unique ts; track hours; dt median/p90/p95/max and
  gap fractions >1/3/6/12/24h; gap implied speed and distance jumped; gap-across-sector/MPA;
  gap receiver/rssi context; local reception density from ALL ships in that sea (train for AS,
  unlabelled+test for BB) to separate coverage loss from deliberate dark; rssi vs dist_shore
  correlation and T/S anomalies; unique firmware/ais_class/msg_type/dim_bow/dim_stern/draught/
  destination counts; dims vs registry length mismatch. Sentinels masked (E6), duplicates
  tracked but rates dedup-based (E7).

Group 2 — Kinematics and motion:
  haversine step speed, sog - calc_sog, acceleration/jerk, heading-COG slip, COG-current
  alignment, sog - current_speed, rot vs actual angular rate, net/gross straightness and
  windowed straightness, spatial variance/hull area; fishing-pattern signatures (survey-line
  regularity/turn angles, purse-seine cumulative signed turn loops + speed collapse, longlining
  3-phase set/soak/haul + revisit overlap), anchor swing circle, offshore loiter. All on masked
  data.

Group 3 — Stated intent vs observed:
  nav_status=1/5 while sog>2; nav_status=0 while sog<0.5; fishing pattern without nav_status=7;
  per-ping destination normalization and bearing/closing-distance to the declared port (as-of,
  E1); night/day differences in sog, slow share, gap rate, MPA activity.

Group 4 — Spatial side tables (E1 enforced):
  point-in-polygon MPA per ping and shares; frac slow/fishing in MPA; distance to MPA boundary;
  per-ping sector+date+gear licence match (valid_from <= ping_date <= valid_to), expired /
  other-sector / other-gear flags; distance to commercial/fishing ports and offshore anchorage;
  port_calls as-of counts/durations/last-port sea/time-since-departure.

Group 5 — Registry / owner network (E1 strict UTC):
  length, tonnage, year built, has_imo, tonnage/length, draught stats + mid-track change;
  n_flag/n_name changes and days since (date < date(track_start)); owner fleet size, shell
  flag, owner mean reg changes, owner type entropy. OWNER GUARD (E2 binding): for ships in
  work/reports/c1_owner_fold_guard.csv, owner-derived features MUST be NaN/masked with an
  availability flag; do not silently use them.

Group 7 — Weather/sea-relative:
  store raw components plus a fold-aware transform: per-fold AS z-scores/quantiles fitted on
  the training folds only; BB stats from the label-free unlabelled+test pool. No global
  full-train normalisation. Provide sin/cos current direction.

IMPLEMENTATION REQUIREMENTS
- Use DuckDB/Polars and the cached cleaned pings; compute per split independently. Respect E1,
  E6, E7. Never compute cross-split statistics except the label-free BB pool for Group 7 at
  transform time (document it).
- Output: work/features/fe1_base.parquet (or split files) with ship_id + feature columns,
  a machine-readable work/features/fe1_feature_manifest.csv (feature, group, decision
  KEEP/RELATIVISE/DROP, source), and work/scripts/fe1_featurize.py (reusable, deterministic).
- Gate against the C2 manifest: DROP features must NOT appear as model inputs; RELATIVISE
  features appear only through the fold-aware transform (no raw versions in production).
- Provide a small validation script/check: schema checks, no DROP leakage, no label read,
  owner-guard masking applied, -inf/inf/NaN handling explicit, two-run byte-identical.
- Keep memory <= ~12 GB and runtime reasonable on 6 cores; cache intermediates under
  work/features/cache (gitignored).
- Add work/reports/FE1_report.md: feature inventory/counts per group, E1-E10 audit, owner-guard
  handling, fold-aware transform contract for modelling, runtime/size, and label-free statement.

FOLDED-IN DOC NOTES (from C3-FIX review)
- C3_FIX_report: reword "within run-to-run noise" to attribute the change to the seed/
  categorical fix; note the clean p=0.8 subset drop 0.7222->0.6111 as small-subset diagnostic.
- C3_report §10: add or cross-reference the C3-FIX changes (seed, categorical parity,
  regenerated outputs).
- Commit; wake files gitignored; `git status --short` empty.

STRICT CONSTRAINTS
- NO labels of any kind; no train_labels.csv read; no label-derived features; no test
  hand-labelling; no sample_submission label values; no leaderboard; no external data/token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No model training and no submission. Keep artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE1 per-ship features complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE1_report.md" --environment local
Use --outcome failed only if you could not finish.
