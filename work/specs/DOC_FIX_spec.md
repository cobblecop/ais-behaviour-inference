> **SUPERSEDED — use `work/docs/MANDATORY_SPEC_BLOCK.md` (strict UTC rule, 84/21/24).** This spec predates the strict `registry_history.date < date(track_start)` UTC boundary and may mention the looser `date < track_start` rule. Do not implement from this file; follow the mandatory block.

Task DOC-FIX — final documentation corrections before A3

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`; read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md first.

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
========================================================================

WHAT TO FIX (all documentation-level; no model code, no labels, no data changes)

1. work/docs/DARKFLEET_PLAN_v2.md line 31 — the same-day as-of boundary wording is logically
   backwards. Recompute the exact registry_history counts from the data under BOTH rules:
   (a) `date < track_start` with date at midnight (same-day INCLUDED) and
   (b) `date < date(track_start)` (same-day EXCLUDED). Then choose the STRICT rule (b) as the
   enforced E1 boundary, write the exact comparison formula, and give the exact counts under
   that rule (the earlier 82/21/24 were at/after track start; state how many are same-day and
   how many are later days per split). Remove the misleading parenthetical.
2. work/reports/A2_report.md line 199 — replace "Consistent with the plan's NOTE N2 ('registry
   is de facto safe')" with wording that says the plan previously claimed de facto safe,
   now corrected in A2-FIX, and that E1's `date < date(track_start)` filter is mandatory.
3. README.md line 57 and pyproject.toml lines 31-33 — remove the dangling "E4 waiver" wording;
   point instead to "work/reports/A2_FIX_report.md §4 (E4 goal met: repo-local .venv + uv.lock)".
   Do not invent a waiver; there is none for the venv.
4. work/scripts/a2_part6_sectors_licences.py docstring lines 13-14 — replace the sibling-venv
   path with `uv run work/scripts/a2_part6_sectors_licences.py` (or the repo-local
   `.venv/bin/python`), so the documented command matches the pinned E4 setup. Re-run the
   script with that command to prove the documented invocation works and that its assertions
   still pass (numbers unchanged: 48,314 present / 4,645 absent; out-of-grid train 19.19%,
   unlabelled 16.25%, test 16.19%).
5. work/reports/A2_FIX_report.md — correct the uv.lock size note to 99,188 bytes (~97 KiB).
6. .gitignore — remove the stray `uv.lock.is-ok` entry.
7. Git handoff — commit these fixes AND all wake files currently untracked under
   work/specs/ (or add a documented wake-file policy if you prefer ignoring them; committing
   is preferred for durability). Verify `git status --short` is clean and report it. Keep
   exactly the intended files tracked; never commit raw data, credentials or .venv.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics or label-derived features.
- Do NOT modify, move, rename or delete any *.parquet/*.csv data file; MD5s must still match the A1 baseline.
- Do NOT train a model, write production features or a submission.
- Do NOT use external data, leaderboard feedback, or handle the Kaggle token.

DELIVERABLE
Write work/reports/DOC_FIX_report.md with the before/after text, the recomputed registry counts
under both boundary rules, the script re-run output, and final git status. Finish with exactly
one worker_done (IDs inserted at dispatch).
