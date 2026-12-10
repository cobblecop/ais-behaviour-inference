Task C3 — Noisy-label evaluation hygiene (original Workstream C)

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

TASK — build the noisy-label EVALUATION harness. Labels are used for supervised training and
evaluation on TRAIN ships only. Record a W-C3-1 waiver.

Do NOT use labels as features, do NOT infer anything about unlabelled/test ships, do NOT use
sample_submission label values, leaderboard, external data or the Kaggle token.

1. Consume the C1 folds: use `work/reports/c1_folds_primary.csv` (StratifiedGroupKFold groups;
   do not make random splits). Join `work/reports/c1_owner_fold_guard.csv` and EXCLUDE
   owner-derived features for guarded ships (simplest: do not include owner-derived features at
   all in C3).
2. Build a compact LABEL-FREE feature set from the C2 manifest: include only KEEP features and
   RELATIVISE features computed as per-fold/per-sea quantiles/ranks (never raw); never include
   DROP features (raw lat/lon, raw IDs, raw weather, month/day, owner_fleet_size, is_imo, etc.).
   No label-derived features. Keep the matrix small enough for fast OOF runs.
3. Produce OUT-OF-FOLD predictions for all 25,000 train ships using the C1 folds: train a fast
   diverse ensemble (e.g. LightGBM + XGBoost/CatBoost or LightGBM with 3 different seeds) with
   SEED=20261210, class-balanced weights. Every prediction for a ship comes from a model that
   never saw that fold. No in-sample predictions.
4. Evaluation metrics, all computed on the OOF predictions:
   a. Standard macro-F1 over all 25,000 train ships (and per-class F1/recall/precision).
   b. Clean-subset macro-F1: define a CLEAN SUBSET out-of-fold, e.g. samples where ensemble
      agreement is high (>=2 of 3 models predict the given label) and the predicted probability
      of the given label is above a fixed pre-registered threshold (choose e.g. 0.7 and also
      report 0.5/0.8 sensitivity). Report subset size and macro-F1 on it.
   c. A confident-learning style noise estimate: per-class joint distribution of given vs
      predicted labels, estimated error rate, and a list of likely mislabelled ships (ship_id +
      given label + predicted label + confidence) as DIAGNOSTIC output.
   d. Report both standard and clean-subset macro-F1 side by side, with a clear statement that
      the clean subset is diagnostic/optimistic and MUST NOT be used for model selection,
      tuning, or training.
5. Demonstrate the harness on at least two candidate evaluation settings (e.g. uniform weights
   vs balanced weights, or two feature subsets) so it is reusable; the comparison must be based
   on standard OOF macro-F1, with clean-subset metrics reported alongside, not used to pick.
6. Deliverables: work/scripts/c3_noisy_eval.py, raw outputs under work/reports/, a diagnostic
   likely-mislabel CSV (ship_id, given, predicted, confidence; train ships only) clearly marked
   DIAGNOSTIC-ONLY and not importable as features, and work/reports/C3_report.md with metrics,
   per-class table, noise estimate, leakage caveats, E1-E10 audit, and W-C3-1.
7. Fold in the cosmetic C2 cleanup: remove `frac_in_mpa` from `ALREADY_RELATIVE` in
   work/scripts/c2_adversarial_validation.py (precedence already makes it RELATIVISE); confirm
   no output change is required or regenerate consistently.
8. INDEX: add C3 spec/report/script/output and diagnostic CSV rows. Two consecutive runs
   byte-identical. Commit; wake files gitignored; `git status --short` empty.

STRICT CONSTRAINTS
- Labels are train-only: model targets and evaluation only. No label-derived feature/model
  input/prediction/test path; no test hand-labeling; no submission.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No external data, leaderboard or Kaggle token. Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "C3 noisy-label evaluation complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C3_report.md" --environment local
Use --outcome failed only if you could not finish.
