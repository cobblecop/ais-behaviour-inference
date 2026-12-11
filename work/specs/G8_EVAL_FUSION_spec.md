Task G8-EVAL-FUSION — evaluate Group 8 OOD + CORAL/DANN tabular fusion (time-boxed)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.
This is a bounded experiment; prioritize Stage 1 and honest reporting. No submission change.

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

STAGE 1 — Group 8 OOD evaluation (do this first)
- Inputs: work/features/fe_group8.parquet (35 features: 24 emb, 3 recon, 7 ptype, discrepancy)
  and work/scripts/group8_transform.py (relativise_group8). Use ALL embeddings/recon errors
  relativised per sea/fold (fold-fitted AS stats, BB label-free pool), ptype/discrepancy
  AUXILIARY (clip/rank), never split/domain as inputs.
- Reference A: FE1-only LGBM-A on C1 primary (0.3294). Variant B: FE1 + relativised Group 8.
  Same folds/hyperparams/seed. Report OOF macro-F1, top-1, per-class and paired bootstrap.
- OOD evaluation is mandatory: C1 primary, leave-one-region-out (C1 region folds), and temporal
  holdout (C1 temporal). Do NOT rely on random CV. Report Group 8's delta on each.
- Honest conclusion: ship Group 8 only if OOD macro-F1 improves (bootstrap CI excluding 0) or
  targeted rare classes improve without broad degradation; otherwise drop it.

STAGE 2 — Tabular fusion with CORAL/DANN (time-boxed, only after Stage 1)
- Build a small PyTorch MLP (CPU; deterministic, SEED=20261210) on FE1 features +
  relativised Group 8 embeddings. Train on AS labels with C1 primary folds; use BB
  (unlabelled+test) features as unlabeled target.
- Compare: (i) MLP no adaptation, (ii) MLP + CORAL (second-order feature alignment loss),
  (iii) MLP + DANN (gradient-reversal domain classifier). Report AS OOD macro-F1, domain AUC
  (AS vs BB) and target confidence/entropy; compare to LGBM-A. Keep the net small; early stop;
  document compute/time. If time is short, report Stage 2 as partial with exact blockers.
- CORAL/DANN may use BB FEATURES only (label-free); no BB/test labels; no test hand-labelling.
- Recommendation: use fusion only if it beats LGBM-A on AS OOD macro-F1 without rare-class
  regression; otherwise keep LGBM-A and move to Section 5.

DELIVERABLES
- work/scripts/g8_eval.py and work/scripts/g8_fusion.py (or one script with stages), OOF/metrics,
  work/reports/G8_EVAL_FUSION_report.md (Stage 1 table, Stage 2 table, domain AUC, honest
  recommendation, E1-E10, label-free/transductive caveat), INDEX rows.
- Two-run deterministic for Stage 1; Stage 2 seed-deterministic with documented flags.
- Commit code/report/small metrics; do not commit large parquet; no submission change.

STRICT CONSTRAINTS
- Labels TRAIN-only for targets/evaluation; no label-derived features; no test labels; no
  sample_submission/leaderboard/external/token; no data file modification.
- Do not use Group 8 raw embeddings as clean KEEP features; only the relativised contract.

FINISH (exactly once): worker_done with Stage 1 result, Stage 2 result/status, and recommendation.
