Task FE2-FIX — manifest degeneracy, NaN-shift gate, BASE tracking

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0. LABEL-FREE.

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

WHAT TO FIX (label-free; no train_labels.csv)

1. W1 — degeneracy rule: the override `nuniq<=2 AND nz<=0.1%` misses near-constant KEEP columns.
   Tighten it (e.g. `nz_frac <= 1e-3`, or `nuniq<=10 and nz<=65`) and DROP the near-degenerate
   `enc_stitch_gain_*` and `enc_draught_delta_*` columns (7-8 non-zero ships each). Update
   FE2_report §5 so it no longer calls them continuous; regenerate manifest/artifacts.
2. W2 — NaN-rate gate: add a missingness gate to the shift audit, e.g. if
   `|as_nan_frac - bb_nan_frac| >= 0.10` then DROP or RELATIVISE with an explicit missingness
   flag. Re-decide `enc_time_5km_h` (54.21% AS / 24.25% BB NaN) and re-audit the 1-km family
   (`enc_*_1km*`) under the same gate. Regenerate manifest/artifacts.
3. W3 — BASE tracking/dead code: either add `.gitignore` exceptions for the four label-free
   metric CSVs (`baseline_metrics.csv`, `baseline_per_class.csv`, `baseline_confusion.csv`,
   `baseline_calibration.csv`) and commit them, or correct BASELINE_report §7 / FE2_report §9.3 /
   INDEX to say "untracked/regenerable"; remove the dead
   `X = pd.DataFrame({"__i": np.arange(len(base))})` at baseline_model.py:203. Re-verify the
   baseline still runs/asserts (no metric change required).
4. Notes (fix where cheap): make `fe2_symmetry.csv` asymmetry computed (or drop the tautological
   columns) rather than hardcoded 0; rename/describe `enc_gap_pre_h_mean` as inter-encounter gap
   (not pre-AIS gap); rename/describe `st_tug_assist` semantics (either ship is a tug; nav2
   carries disabled status); correct FE2_report §6's overstated AS-BB transduction (no AS–BB
   pairs exist in this data); note sparse train coverage (1,957/25,000 at 1 km, 11,448 at 5 km);
   remove the stray `-l` file (E4).
5. Regenerate FE2 artifacts with two consecutive runs byte-identical; md5s must match A1.
6. Commit only FE2-FIX/BASE-related paths (fe2_*, baseline_model.py, .gitignore, INDEX, reports,
   remove -l). Do NOT touch work/kaggle/*, GROUP8 files, or another worker's files; a separate
   freebuff worker is pushing the Kaggle kernel.
7. Keep the graph label-free; no partner labels; no diagnostic label-tagged episode import.

STRICT CONSTRAINTS
- NO labels; no train_labels.csv read; no label-derived features; no sample_submission/
  leaderboard/external/token; no data file modification.
- No behaviour model/submission in this task.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE2-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE2_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
