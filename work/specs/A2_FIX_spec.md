> **SUPERSEDED — use `work/docs/MANDATORY_SPEC_BLOCK.md` (strict UTC rule, 84/21/24).** This spec predates the strict `registry_history.date < date(track_start)` UTC boundary and may mention the looser `date < track_start` rule. Do not implement from this file; follow the mandatory block.

Task A2-FIX + repo structure — corrections from the fresh-eyes review

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Python: /home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python (temporary; see repo setup)
Authoritative plan: work/docs/DARKFLEET_PLAN_v2.md (after migration; currently work/docs/DARKFLEET_PLAN_v2.md)
Read work/specs/A2_REVIEW_spec.md and the worker_done review message for full findings.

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

PART 1 — PERSISTENT IN-REPO WORK LAYOUT (do this FIRST)
Because /tmp can be wiped on power loss, ALL specs, reports, logs, scripts and plans must live in the repo from now on. Create and use:
    work/specs/      self-contained task specifications and wake messages
    work/reports/    A1/A2/A2-FIX reports and audit output
    work/scripts/    reproducible analysis scripts
    work/logs/       command logs
    work/docs/       authoritative plan + mandatory block + index
    work/audit/      E1-E10 audit logs and waivers
    src/             future production code
    notebooks/       future Kaggle notebook
    outputs/         submissions and model artifacts (gitignored except final submission)
- Copy every existing artifact from /tmp/opencode into the matching folder above (A1_spec, A1_env_report, REVIEW_spec, DARKFLEET_PLAN_v2, MANDATORY_SPEC_BLOCK, A2_spec, A2_report, A2_REVIEW_spec, and any A2 scripts you can locate). Preserve content; rewrite internal path references to repo-relative paths.
- Create work/INDEX.md naming the authoritative copy of each artifact and marking /tmp/opencode copies as stale/non-authoritative. Do not delete anything from /tmp/opencode; just stop using it.

PART 2 — APPLY THE REVIEW CORRECTIONS
1. In work/reports/A2_report.md, fix Finding 1 (licence dialect buckets): actual values are 48,314 rows match sectors.csv verbatim; absent 4,645 = 400 AS-dash + 481 BB-dash + 1,611 AS out-of-grid + 2,153 BB out-of-grid (8.77%). The reported "AS-dash 881" and "2,148 out-of-grid" are wrong. State that the A3 normaliser must handle BOTH AS-{n}-{m} and BB-{n}-{m} dash dialects, and route genuinely out-of-grid IDs to OUT_OF_GRID (unknown licence), NOT to unlicensed.
2. Fix Finding 2 (sector coverage): state explicitly that in-grid means lat AND lon inside the box. Report per-split out-of-grid fractions: train 19.2% (80.8% in-grid), test 16.19% (83.81% in-grid), unlabelled 16.25% (83.75% in-grid). Remove the misleading "~19%" blanket statement.
3. Add a saved reproducible script work/scripts/a2_part6_sectors_licences.py that recomputes both findings from the raw CSVs, and save its raw output to work/reports/a2_part6_output.txt. No labels may be read by this script.
4. In work/docs/DARKFLEET_PLAN_v2.md: delete the false sentence claiming registry_history is "de facto safe (all changes precede track start)"; replace with "A2 found 82/21/24 registry changes at/after track start in train/unlabelled/test, so E1's date < track_start filter is mandatory and the same-day boundary must be decided explicitly." Correct the date ranges to train 2026-06-01..08-30, unlabelled 2026-09-29..11-29, test 2026-10-01..11-29. Update all /tmp/opencode path references to work/... paths.
5. E10 waiver: in work/audit/E10_waivers.md and the A2 report, record an explicit waiver for the label-free diagnostic adversarial LightGBM (a2_part5b_adv.py). Mark its 12 ping-derived aggregates DIAGNOSTIC-ONLY and state that A3/A4 must NOT import them as production features. Also note the sample_submission format check read only one placeholder label and carried no signal; future format checks should use usecols=['id'].
6. Note for A3 in the plan/index: registry_history has 5,624 null old_value/new_value (use presence flags); licences.gear uses longline/purse_seine/trawl while the label is purse_seining (explicit mapping needed).

PART 3 — STRUCTURE THE REPO PROPERLY
- Update .gitignore: ignore raw *.parquet, *.csv, .venv/, __pycache__/, .ipynb_checkpoints/, kaggle.json, .kaggle/, outputs/* (except outputs/submission.csv if/when it exists). Keep work/, src/, notebooks/, docs at root as tracked text.
- Create pyproject.toml with the verified dependency versions (python 3.12, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1, polars 2.2.0, duckdb 2.0.1, shapely 2.2.0, optuna 5.1.0, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, scikit-learn 1.9.1, torch 2.15.0+cpu as available) and generate uv.lock with uv lock. If a workspace-local .venv can be created with uv sync in reasonable time, do it; otherwise record an explicit E4 waiver explaining that the sibling venv is still in use and the lockfile is the reproducibility source.
- Write README.md with the directory layout, the exact install/run commands, the no-leakage rules summary, and the Kaggle-private-notebook requirement.
- Make ONE git commit containing only code/docs/specs/reports/scripts/pyproject/uv.lock/.gitignore/README. Do NOT add any raw data file. Verify `git status --short` afterwards and report it. Do not commit the Kaggle token or any credentials.

STRICT CONSTRAINTS (carry forward)
- Do NOT open train_labels.csv; no label statistics; no label-derived features. All corrections use only feature-side CSVs (sectors, licences, registry, ports, vessels).
- Do NOT modify/move/rename/delete any *.parquet or *.csv data file; keep A1 md5 baseline intact.
- Do NOT train a new model (the diagnostic one is already logged). Do NOT write production feature code or a submission.
- Do NOT use external data, leaderboard feedback, or handle the Kaggle token.

DELIVERABLE
Write work/reports/A2_FIX_report.md with the corrected numbers, the file layout created, the E1-E10 audit log, uv.lock/venv status, and git status. Finish with exactly one worker_done (IDs inserted when dispatched).
