Task PSEUDO — test pseudo-labelling on the 25k unlabelled BB tracks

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
    if disclosed (see E10 W4); it is not an ad-hoc label-read precedent; new label analysis needs
    fresh authorization and must create no new label-derived artifact.
=======================================================================================

TASK — pseudo-label the 25,000 UNLABELLED BB tracks and test whether adding them to training
improves AS OOD performance. Labels are TRAIN-only; pseudo-labels are MODEL PREDICTIONS on
unlabelled data (no external labels).

INPUTS
- Cleaned ensemble base (CONFLEARN ec5e550): cleaned weights, ensemble recipe, FE1 features.
  Use the cleaned ensemble as teacher/student recipe.
- Unlabelled BB: unlabelled_pings.parquet -> FE1 features + fold_relativise as usual.
- C1 primary/region/temporal folds for AS OOD evaluation.

CRITICAL NESTED PROTOCOL (no AS validation leakage)
- For each outer C1 fold k: train the TEACHER on the OTHER folds only (cleaned weights as
  appropriate), predict the 25k unlabelled BB ships, select pseudo-labels, train the STUDENT on
  training folds + pseudo-labelled BB (weighted), evaluate on held-out AS fold k against ORIGINAL
  labels. The teacher must never see fold k's labels, so pseudo-labels cannot encode them.
- Compare: student without pseudo-BB vs student with pseudo-BB. Same recipe/folds/seed.
- For the final artifact: train teacher on all train, pseudo-label unlabelled, train student,
  produce test probabilities (do not change submission yet).

PSEUDO-LABEL SELECTION (pre-register)
- Per-class confidence thresholds (e.g. max prob >= 0.9, with higher thresholds for rare
  classes); class-balanced quotas/caps (e.g. <= 2,000 per class, min 50 only if confident);
  exclude identity_swap/rescue_assist unless very high confidence; document exact thresholds.
- Compare hard pseudo-labels vs soft (probability/weight) pseudo-labels; use class-balanced
  sample weights; never allow pseudo-labels to dominate (cap total pseudo weight).
- Diagnostics: pseudo-label class distribution, coverage, confidence, teacher-student agreement,
  and prediction shift on the test set. No test pseudo-labelling.

EVALUATION
- AS OOD (primary/region/temporal) macro-F1, per-class, paired bootstrap (1,000, seed 20261210)
  vs the no-pseudo student. Clean-subset diagnostic only.
- Honest caveat: BB has no labels, so BB accuracy cannot be measured; report domain/confidence
  diagnostics and the AS OOD proxy. Do not claim BB gains beyond the evidence.
- Recommendation: adopt pseudo-labelling in Section 5 only if AS OOD macro-F1 improves with a CI
  excluding 0 or is neutral with better target confidence/coverage; otherwise skip.

DELIVERABLES
- work/scripts/pseudo_label.py, pseudo-label table (unlabelled ship_id, chosen label/prob/weight),
  OOF/test probabilities for the chosen student (gitignored if large), metrics CSVs, and
  work/reports/PSEUDO_report.md (thresholds, coverage, nested table, bootstrap, diagnostics,
  E1-E10, recommendation), INDEX rows.
- Two-run deterministic; commit code/report/small artifacts; no submission change; no data
  modification. Do not import label-bearing diagnostics as features.

STRICT CONSTRAINTS
- No test labels, no test pseudo-labelling; only the 25k unlabelled BB tracks.
- No external AIS/data/token; no sample_submission labels; no hand-labelling.
- Pseudo-labels are predictions, not labels; nested teacher protocol is mandatory.

FINISH (exactly once): worker_done with nested OOF macro-F1 (no-pseudo vs hard vs soft), pseudo
coverage/class distribution, and recommendation.
