Task G6-ABLATION — measure Group 6 feature value on the best single model (LGBM-A)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.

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

TASK — controlled ablation on the existing best single member (LGBM-A from baseline_model.py).
Labels are TRAIN-only for model targets/evaluation (W-ABL-1). No new label-derived features.

1. Reference A: reproduce LGBM-A on FE1 only (53 KEEP + 55 REL via fold_relativise) using the
   exact C1 primary folds, SEED=20261210, the same LGBM-A hyperparameters and class-balanced
   weights as the baseline, argmax. Target reference single-member OOF macro-F1 ~0.3294
   (the 3-member ensemble baseline is 0.3379; do not change the ensemble).
2. Variant B: A + Group 6 KEEP features from work/features/fe2_encounter.parquet (33 KEEP per
   fe2_manifest.csv; no DROP). Align on ship_id; NaN is allowed and not imputed.
3. Variant C: B + Group 6 RELATIVISE features (7 per manifest) using a LABEL-FREE per-sea/fold
   transform (quantile/rank fitted on training-fold AS ships and the label-free BB pool; no
   global full-train fit; document the transform). Do not add Group 6 DROP.
4. Do NOT include Group 8 in this ablation (region-carrying; deferred). Do not use any DROP
   feature. Do not change the C1 folds or the LGBM-A hyperparameters across A/B/C.
5. Report: OOF macro-F1, top-1 accuracy, per-class F1/recall and delta vs A, per-fold metrics, and
   a paired bootstrap (ship-level, e.g. 1,000 resamples, SEED=20261210) for the macro-F1 delta.
   Pay special attention to pairwise/rare classes: fuel_transfer, catch_transshipment,
   rescue_assist, identity_swap, and to at_anchor/rendezvous_wait/drifting_breakdown confusion.
   Save OOF probabilities for A/B/C (parquet/CSV) under work/reports/ or work/features/ with a
   clear label-free note; do not train on test.
6. Decision rule: recommend using Group 6 only if the standard OOF macro-F1 delta is positive
   with a bootstrap interval that does not cross 0, or if it materially improves targeted rare
   classes without degrading the rest. Otherwise recommend keeping FE1-only and focusing Section 5
   on thresholds/rare-class detectors.
7. Fold in the two FE2 documentation corrections: FE2_FIX_report:184 / FE2_report:112-113 AS–BB
   wording (no AS–BB pairs; only BB test↔unlabelled); degeneracy table 4 vs 7/8 (positive-only
   nz rule) — relabel or change rule to !=0.
8. Deliverables: work/scripts/g6_ablation.py, raw outputs, work/reports/G6_ABLATION_report.md
   (A/B/C table, per-class deltas, bootstrap, recommendation, E1-E10 audit, W-ABL-1), INDEX rows.
   Two consecutive runs byte-identical for the reference and augmented OOF predictions.
   Commit; wake files gitignored; `git status --short` empty.

STRICT CONSTRAINTS
- Labels TRAIN-only for targets/evaluation; no label-derived features; no test hand-labelling;
  no sample_submission/leaderboard/external/token; no data file modification.
- No submission change required (this is an ablation; keep the existing submission untouched).

FINISH (exactly once, after work is done):
orca orchestration send --from <your-handle-from-dispatch-brief> --type worker_done --subject "G6 ablation complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/G6_ABLATION_report.md" --environment local
Use the task/dispatch IDs and handle from the dispatch brief.
