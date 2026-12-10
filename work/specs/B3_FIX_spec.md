Task B3-FIX — deterministic discriminator + report corrections

> **Seed history note.** Historical outputs referenced here used seed 42 (B3) / 0 (A2-5b); superseded by the binding project seed 20261210 (C1-FIX).

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative block: work/docs/MANDATORY_SPEC_BLOCK.md.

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

TASK — still LABEL-FREE (do NOT open train_labels.csv). Documentation + script determinism only.

1. Make the AS=0/BB=1 discriminator reproducible (review W1): set
   `random_state=42, deterministic=True, force_row_wise=True` on both LGBMClassifiers (and keep
   `n_jobs` fixed); replace the single 70/30 split with `StratifiedKFold(n_splits=5,
   shuffle=True, random_state=42)` (or repeated splits) and report mean ± spread of AUC and
   importances instead of one run's exact values. Regenerate work/reports/b3_*_output.txt and
   update work/reports/B3_report.md with the stable numbers (headline conclusion should remain
   near-perfect separability and BB pools indistinguishable).
   IMPORTANT — CV CHOICE DOCUMENTATION: in the report, explain explicitly why plain
   StratifiedKFold is correct for this DOMAIN diagnostic (each row is one ship; the domain
   target AS-vs-BB has no group structure across rows, and every ship exists in exactly one
   split, so no cross-domain group leakage is possible), while StratifiedGroupKFold WILL be
   the scheme for E2 behaviour modelling where encounter pairs/components must stay in one
   fold (E2/E3). This addresses the user's instruction to use stratified-group CV wherever
   applicable, and documents why it does not apply here.
2. Correct the sentinel-stability claim (review W2): nav15_share KS = 0.113, not <=0.05. Add it
   to the shift table with its true value and either drop it from the stable list or explicitly
   relativise/mask it. Keep heading511_share (0.050) and rotm128_share (0.045) as stable.
3. Add an A2/B1 reconciliation paragraph (review W3): A2's 0.932 came from a 5-fold model on
   fewer ping-level aggregates while B3's 0.9996 uses cadence/gap features and a different
   split; B3's T_share/dt/gap are per-ship unweighted means whereas A2/B1 reported pooled or
   ping-weighted figures (e.g. S 62.8->68.2 vs B3 T_share 0.391->0.332; dt_med 861/1030 vs B1
   pooled 710/828 and A2 980/1386). Explain the differences as aggregation/feature-set
   differences, not contradictions.
4. Bookkeeping (review N1/N2/N3): add a B3_REVIEW_spec.md row to work/INDEX.md; replace
   `vtype_code`/`flag_code` per-split integer codes with a GLOBAL category mapping (or one-hot),
   or state clearly they are arbitrary codes not to be used as numeric features; restate the
   temporal holdout as approximately 2026-08-10..2026-08-30 (last 3 weeks of AS).
5. Remove the dead code in work/scripts/b3_domain_shift.py (unused `q` query and
   `con.close() if False`) and state that the masked heading_v/rot_v/nav_v columns exist for E6
   compliance and are only used in sentinel shares for B3.
6. Re-run the script; save output; ensure results are stable across two consecutive runs
   (identical AUC/importances within the seeded CV). Update work/reports/B3_report.md numbers.
7. Commit; wake files stay gitignored; verify `git status --short` empty.

STRICT CONSTRAINTS
- Still LABEL-FREE: no train_labels.csv, no label statistics, no sample_submission label values,
  no leaderboard, no external data, no Kaggle token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- The discriminator stays diagnostic-only: no write path, never a model feature or prediction.
- Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B3-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B3_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
