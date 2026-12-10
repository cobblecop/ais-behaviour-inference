Task PROPAGATE-FIX — make the strict registry as-of rule binding before A3

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md.

==================== MANDATORY SPEC BLOCK (verbatim) ====================
NON-NEGOTIABLE ENFORCEMENT (violations stop the task and require a redo):
E1. As-of temporal joins: no post-ping/post-track side-table value may be used. port_calls
    filtered to departure < track_start (prefer arrival < track_start) and never overlapping
    the track; licences require valid_from <= ping_date <= valid_to plus sector+gear match at
    each ping; registry_history date < date(track_start) in UTC (strict; 84/21/24 excluded);
    destination as-of each ping, never backfilled.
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
========================================================================
(The E1 line above is the corrected version — use it verbatim when you update the block file.)

WHAT TO FIX (documentation/config only; no model code, no labels, no data changes)

1. Propagate the STRICT registry as-of rule to all five enforcement surfaces. Replace the loose
   `date < track_start` with the strict, UTC-pinned rule everywhere:
   - work/docs/DARKFLEET_PLAN_v2.md line 11 (§0 E1 contract)
   - work/docs/DARKFLEET_PLAN_v2.md line 72 (feature group 5)
   - work/docs/MANDATORY_SPEC_BLOCK.md line 8 (pasted verbatim into every future worker spec)
   - README.md line 83
   - work/audit/E10_waivers.md line 61 (currently 82/21/24)
   Exact rule: `registry_history.date < date(track_start)` evaluated in UTC, i.e.
   `CAST(date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)`.
   Excluded counts under the strict rule: 84 train / 21 unlabelled / 24 test, of which
   2 / 0 / 0 are same-day train rows and 82 / 21 / 24 are later days. Add a one-line note
   that the loose `date < track_start` would exclude only 82 / 21 / 24 (same-day included).
2. Pin UTC in the plan's §1 SQL formula and in the mandatory block: use
   `CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)` and document the pandas
   equivalent `pd.to_datetime(ts, unit='s', utc=True).tz_convert('UTC').normalize()` so A3 is
   deterministic across DuckDB sessions and pandas.
3. work/reports/A2_report.md registry table: switch the displayed counts to the STRICT
   84/21/24 (2/0/0 same-day, 82/21/24 later-day) so there is no copy-paste risk; keep a note
   about the loose numbers.
4. work/INDEX.md: add rows for DOC_FIX_spec, DOC_FIX_report, DOC_FIX_REVIEW_spec,
   DOC_FIX_REVIEW_wake and this PROPAGATE_FIX set; update the plan status line to
   "A2-FIX + DOC-FIX + PROPAGATE-FIX". Ensure no authoritative path points to /tmp.
5. Git: commit ALL untracked wake/spec files (including DOC_FIX_REVIEW_wake.md) together with
   these fixes; verify `git status --short` is clean and report it. Never commit raw data,
   credentials, token or .venv.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics or label-derived features.
- Do NOT modify, move, rename or delete any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- Do NOT train a model, write production features or a submission.
- Do NOT use external data, leaderboard feedback, or handle the Kaggle token.

DELIVERABLE
Write work/reports/PROPAGATE_FIX_report.md listing each of the five edits (before/after), the
UTC formula, the INDEX update, and final git status. Finish with exactly one worker_done (IDs
inserted at dispatch).
