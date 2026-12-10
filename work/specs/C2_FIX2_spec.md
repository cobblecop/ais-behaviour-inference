Task C2-FIX2 — continuous-vs-point-mass labeling and provenance correction

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0. LABEL-FREE task.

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

1. Continuous-vs-point-mass range (review W1): in c2_adversarial_validation.py, the
   "continuous candidates only" single-feature AUC series currently includes point-mass/binary
   features (it computes over `num_cols`). Restrict it to GENUINE continuous features (exclude
   `frac_in_mpa`, `n_port_calls_asof`, `has_imo`, `draught_std`, and any other 0/1 or
   few-value point-mass rows) and report the true min/median/max. Reconcile the old
   0.161 vs 0.1561 attribution: `frac_in_mpa` is a point mass at 0.1561 and must NOT be called
   a continuous candidate. Update C2_report §1/§4(a/b), C2_FIX_report §3, and the raw output
   line accordingly. If a named continuous feature is the true min, name it explicitly.
2. Before/after provenance (review W2): fix C2_FIX_report §2.2 table to the actual manifest
   history: DROP 14 -> 15 (has_imo moves in), RELATIVISE 25 -> 25 (has_imo moves out,
   draught_mean moves in), KEEP 12 -> 11 (draught_mean moves out; has_imo was NOT in KEEP
   before). Do not claim has_imo was previously outside the manifest or in KEEP.
3. Script cleanup (review N1): remove `has_imo` from `ALREADY_RELATIVE` (it is SPECIAL_DROP);
   keep SPECIAL_DROP precedence. Regenerate/confirm outputs.
4. Report note (review N2): in C2_FIX_report §9, explicitly state the manifest and output were
   regenerated in C2-FIX and again in C2-FIX2 if applicable.
5. INDEX: add C2-FIX2 spec/report rows.
6. Determinism: two consecutive runs byte-identical for the regenerated output/manifest.
7. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- LABEL-FREE: do NOT open train_labels.csv; no label statistics; no sample_submission label
  values; no leaderboard; no external data; no Kaggle token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No behaviour model, no submission. Adversarial diagnostics stay diagnostic-only.
- Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "C2-FIX2 complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C2_FIX2_report.md" --environment local
Use --outcome failed only if you could not finish.
