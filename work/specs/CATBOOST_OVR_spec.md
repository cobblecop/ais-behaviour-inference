Task CATBOOST-OVR — add CatBoost + one-vs-rest rare-class models (Section 5 step 1)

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

BASE
- FE1 features: 53 KEEP + 55 REL via fold_relativise on the exact C1 primary folds.
- OOF CONFIDENT-LEARNING WEIGHTS (STRICTER, adopted): for EACH outer C1 fold k, recompute the
  soft_conflict confident-learning weights using ONLY the other folds' OOF ensemble
  probabilities/labels (reuse CONFLEARN ec5e550 cleaning code: per-class thresholds, confident
  joint, per-sample q, rare-class protection, <=15% deletion cap), apply them to the training
  rows, train CatBoost/OVR, evaluate on fold k's ORIGINAL labels. This avoids the global
  soft_weight's mild indirect leakage. Use the global conflearn_cleaned_labels.csv weights only
  for the final full-train fit (documented). Keep rare-class protection exact
  (identity_swap/rescue_assist weight 1.0, never deleted).
- Reference nested cleaned ensemble: 0.3698 (CONFLEARN ec5e550).
- Do not use Group 8 or DROP features. No test labels.

A. CatBoost multiclass
- Train CatBoost (catboost 1.2.10, CPU) multiclass on FE1 features with the PER-OUTER-FOLD OOF
  soft_conflict weights described in BASE (not the global weights),
  SEED=20261210, deterministic (`allow_writing_files=False`, fixed random_seed, fixed
  iterations/params; NO early stopping on the outer validation fold — use a fixed iteration
  count or an inner split). C1 primary OOF; test probs from the full-train fit.
- Report OOF macro-F1, top-1, per-class/per-fold, paired bootstrap (1,000, seed 20261210) vs the
  cleaned soft-vote ensemble 0.3698. Then evaluate adding CatBoost to the ensemble (equal
  soft-vote and nested-weight) — choose only on nested OOF, not the full OOF.
- Save CatBoost OOF/test probs and the candidate ensemble probs.

B. One-vs-rest rare-class models
- For each rare class: identity_swap, rescue_assist, sanctions_tanker, gps_spoofing,
  mpa_fishing, unlicensed_fishing (and optionally research_survey/longlining if time), train a
  binary LightGBM or CatBoost one-vs-rest on FE1 features + FT/CT edge scores where relevant,
  using the PER-OUTER-FOLD OOF soft_conflict weights (rare-class protected). Fixed iterations or
  inner early stopping;
  no outer-fold leakage. C1 primary OOF; test scores from full-train fit.
- Report AP, precision/recall at thresholds/top-k, per-fold; compare to the ensemble's class
  probability as a baseline. For identity_swap also include the track-discontinuity heuristic
  scores if available; be honest if not separable.
- Output per-ship OVR scores for train/unlabelled/test (label-free artifacts; do NOT include
  labels/y in the feature rows) and a small metrics table. Recommend which OVR scores, if any,
  should override/boost Section 5 (only with AP/CI support).

C. Deliverables
- work/scripts/catboost_ovr.py, OOF/test probs (gitignored if large), metrics CSVs,
  work/reports/CATBOOST_OVR_report.md (CatBoost table, ensemble-add result, OVR AP/PR table,
  recommendation, E1-E10 audit, W-CB-1), INDEX rows. Two-run deterministic for CatBoost and OVR
  scores; commit code/report/small metrics; no submission change; no data modification.
- Do not touch PSEUDO/FE2/G8/Section5 files; a PSEUDO finalize worker may run concurrently.

STRICT CONSTRAINTS
- Labels TRAIN-only for training/evaluation; no label-derived features; no test hand-labelling;
  no sample_submission/leaderboard/external/token; no data modification.
- OVR scores are model predictions; no labels in output feature rows.

FINISH (exactly once): worker_done with CatBoost OOF macro-F1 (+ ensemble delta) and the OVR
AP/PR table with a clear recommendation.
