Task A3-UNBLOCK — final documentation hygiene before A3 implementation

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative block: work/docs/MANDATORY_SPEC_BLOCK.md (strict UTC rule).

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

WHAT TO FIX (documentation/config only; no model code, no labels, no data changes)

1. Replace the BROKEN pandas date expression everywhere it is documented as equivalent to the
   SQL strict rule. Broken form: `pd.to_datetime(ts, unit='s', utc=True).tz_convert('UTC').normalize()`
   (raises TypeError on a Series). Correct Series form:
   `pd.to_datetime(ts, unit='s', utc=True).dt.normalize()`
   (or `.dt.tz_convert('UTC').dt.normalize()`).
   Update: work/docs/DARKFLEET_PLAN_v2.md line 40; work/docs/MANDATORY_SPEC_BLOCK.md line 10;
   work/reports/PROPAGATE_FIX_report.md lines 36/62/79; work/specs/PROPAGATE_FIX_spec.md line 52.
   Keep any DatetimeIndex-specific form clearly separate. Add a small runnable check script
   work/scripts/check_utc_date_boundary.py that applies the corrected Series expression to the
   actual ping `ts` column per split and asserts the strict counts are 84/21/24 excluded
   (loose 82/21/24), with 2/0/0 same-day train rows. Save output to
   work/reports/check_utc_date_boundary_output.txt. This script must NOT read train_labels.csv.
2. Add a prominent "SUPERSEDED — use work/docs/MANDATORY_SPEC_BLOCK.md (strict UTC rule,
   84/21/24)" banner at the top of these historical specs so no worker inherits the loose rule:
   work/specs/A2_spec.md, work/specs/A2_FIX_spec.md, work/specs/DOC_FIX_spec.md.
   Add a one-line "superseded by strict 84/21/24" note next to the loose 82/21/24 records at
   work/reports/A2_FIX_report.md lines 78 and 154.
3. Establish a permanent wake-file policy to stop the recurring dirty-git loop: add
   `work/specs/*_wake.md` to .gitignore (the files stay on disk inside the repo, so they remain
   durable against /tmp wipes), remove from work/INDEX.md any rows that list wake files as
   committed records, and soften the claim in work/reports/PROPAGATE_FIX_report.md line 110
   ("including PROPAGATE_FIX_*") to reflect that wake files are ignored, not committed.
4. work/INDEX.md line 24: update the A2_report status to
   "A2-FIX + DOC-FIX + PROPAGATE-FIX + A3-UNBLOCK"; verify no authoritative path points to /tmp.
5. Commit these fixes; verify `git status --short` is genuinely clean (wake files ignored) and
   report it. Never commit raw data, credentials, token or .venv.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics or label-derived features.
- Do NOT modify, move, rename or delete any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- Do NOT train a model, write production features or a submission.
- Do NOT use external data, leaderboard feedback, or handle the Kaggle token.
- All artifacts stay in the repo's work/ tree.

DELIVERABLE
Write work/reports/A3_UNBLOCK_report.md with before/after text for each fix, the boundary-check
script output, and final git status. Finish with exactly one worker_done (IDs inserted at dispatch).
