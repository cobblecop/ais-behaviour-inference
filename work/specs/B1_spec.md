Task B1 — Ping-level data quality & physics audit (original Workstream B)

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
E10. Record an E1-E10 audit in your report; any deviation needs a written waiver.
=======================================================================================

WHAT TO DO — read-only, label-free audit of the AIS pings

Context: A2 already covered sentinels, exact-duplicate rate, ts ranges, receiver mix and domain shift. B1 must go DEEPER on the ping-level physics and explicitly reconcile any overlap or disagreement with A2. Do NOT overwrite A2 artifacts.

For EACH split (train_pings, unlabelled_pings, test_pings):
1. Missingness & placeholders: confirm null counts per column; sentinel rates for heading=511,
   rot=-128, nav_status=15; categorical placeholders in destination (blank, UNKNOWN, ORDERS,
   etc.), receiver, ais_class, firmware, msg_type. Report rates as tables.
2. GPS jitter scale: identify near-stationary consecutive ping pairs (e.g. sog < 0.5 kn and
   small dt) and estimate positional noise from step-distance distribution using robust
   statistics (median, MAD, p95) per receiver (T/S), ais_class and msg_type. Also compute the
   fraction of steps where reported sog disagrees badly with haversine-derived speed, and the
   fraction of implausible jumps (>30 kn implied). This is diagnostic only — do NOT build features.
3. Duplicate structure: exact duplicate rows vs (ship_id, ts) duplicates with differing payloads;
   break down by split and receiver; confirm or reconcile A2's 0.99% exact-pair result.
4. Timestamp intervals per receiver: dt quantiles (median/p90/p99/max), fraction of gaps
   >1h/3h/6h/12h/24h, and reporting cadence, broken down by receiver T vs S and (where cheap)
   msg_type / ais_class. Separate regular cadence from long coverage gaps.
5. rssi physics: distributions by receiver, correlation of rssi with dist_shore_km for
   terrestrial T pings, and the anomalous fraction of T pings far offshore with high rssi
   (a diagnostic for spoofing-style inconsistency). No labels involved.
6. Speed/course sanity: sog range and implausible values, cog/heading agreement when heading is
   valid, rot availability vs observed angular change, and cog-vs-current_dir / sog-vs-current_speed
   summaries. Report only; no features produced.

DELIVERABLES (all inside the repo)
- work/scripts/b1_ping_quality.py — reproducible, label-free audit script (use `uv run`).
- work/reports/b1_*_output.txt — raw tables/values from the script.
- work/reports/B1_report.md — concise findings per split, a clear "what B1 adds beyond A2" section,
  an explicit reconciliation of any differing numbers with A2, and an E1-E10 audit log.
- Housekeeping from the last review (small, clearly separate): add A3_UNBLOCK_spec /
  A3_UNBLOCK_REVIEW_spec / A3_UNBLOCK_report rows to work/INDEX.md, add
  check_utc_date_boundary.py and its output to the scripts/raw-output tables, correct
  "11 wake files" to 12 in work/reports/A3_UNBLOCK_report.md, and add
  `uv run work/scripts/check_utc_date_boundary.py` to README.md. No authoritative /tmp paths.
- Commit these artifacts; wake files are gitignored, so `git status --short` must stay clean.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics, no label-derived features, no sample_submission
  label values, no leaderboard feedback, no external AIS data, no Kaggle token.
- Do NOT modify, move, rename or delete any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- Do NOT write production features, train a model, or create a submission. Diagnostic aggregates only.
- Do NOT import the A2 diagnostic adversarial aggregates into any deliverable (E10 waiver W1).

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B1 ping-level quality & physics audit complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B1_report.md" --environment local
Use --outcome failed only if you could not finish.
