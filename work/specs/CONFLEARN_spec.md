Task CONFLEARN — OOF Confident Learning noise cleaning + nested evaluation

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

TASK — implement and evaluate OOF Confident Learning (CL) on the frozen ensemble.

INPUTS
- Frozen soft-vote ensemble OOF probabilities: ensemble_oof_probs.parquet (25,000x22: ship_id,
  fold, y, pred, 18 p_*); member OOF: ensemble_member_oof.parquet; C1 primary folds.
- C3 harness outputs if useful for comparison. Do NOT modify source data; do not use test labels.
- Labels are TRAIN-only targets/evaluation (W-CL-1).

METHOD
1. Confident Learning (Cleanlab-style) on OOF probabilities:
   - estimate the confident joint / per-class thresholds (e.g. per-class self-confidence
     threshold), class-conditional noise rates, and per-sample label-quality score;
   - identify likely mislabelled TRAIN ships (given vs predicted), with confidence;
   - protect rare classes: do NOT delete identity_swap (78), rescue_assist (97), or any class
     with <150 examples without an explicit waiver; cap deletion per class (e.g. <= 15%).
2. Nested evaluation (critical): for each outer C1 fold, estimate CL noise/cleaning using ONLY
   the other folds' OOF predictions and labels; train a model on the cleaned/downweighted
   training folds; evaluate on the held-out outer fold against its ORIGINAL labels. Compare to
   the baseline model trained on all training-fold labels (same LGBM-A/ensemble recipe).
   Report standard OOF macro-F1, per-class F1, clean-subset macro-F1 (diagnostic), deletion and
   downweighting rates, and the CL noise estimate. Use paired bootstrap (1,000, seed 20261210).
3. Cleaning variants to compare (time-boxed, at least 2):
   - hard deletion of high-confidence conflicts (rare-class-safe);
   - soft sample weights (1 - label_quality or noise-rate-based), no deletion;
   - optionally label smoothing / noise-transition reweighting.
   Choose the variant on nested OOF macro-F1; never select on the clean subset.
4. If cleaning improves nested OOF or is neutral with better rare-class behavior, produce cleaned
   labels/weights for Section 5 and a cleaned ensemble retrain; otherwise recommend keeping the
   original labels. Do not change the current submission in this task.
5. Report the CL diagnostics (confident joint, off-diagonal, per-class noise estimates) as
   DIAGNOSTIC-ONLY; the likely-mislabel table is train-only and must never be imported as a
   feature or used to hand-label test ships.

DELIVERABLES
- work/scripts/conflearn.py, metrics CSVs, cleaned labels/weights artifact (train-only,
  diagnostic), work/reports/CONFLEARN_report.md (method, nested protocol, variant table,
  per-class deltas, noise estimate, recommendation, E1-E10, W-CL-1), INDEX rows.
- Two-run deterministic for the CL diagnostics and nested metrics; commit code/report/small
  artifacts; no submission change; no data modification.

STRICT CONSTRAINTS
- No test/unlabelled labels; no sample_submission/leaderboard/external/token; no label-derived
  features; cleaning is for TRAIN targets only; no hand-labelling test.
- Do not use Group 8 or DROP features.

FINISH (exactly once): worker_done with nested OOF macro-F1 for baseline vs cleaning variants,
chosen variant, rare-class protection, and recommendation.
