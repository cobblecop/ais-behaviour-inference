Task SECTION5 — nested thresholding + rare-class detectors + final submission

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.
Priority: P0 thresholds + new submission; P1 rare binary detectors; P2 identity_swap heuristic;
P3 Saerens prior. Report partial progress honestly if time runs out.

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
- Adopted nested ensemble-add (CATBOOST-OVR e5f44b9; nested OOF macro-F1 0.3791):
  `ensemble_add_weighted_oof_probs.parquet` (25,000x22) and
  `ensemble_add_weighted_test_probs.parquet` (15,000x20: ship_id, pred, 18 p_*). Use only
  p_* / pred as the probability base; never use y/fold as features. This is the honest nested
  selection (CatBoost primary global-weight 0.3757 is disclosed only).
- Cleaned weights for any retraining: `conflearn_cleaned_labels.csv` (`soft_weight`,
  `chosen_variant`); use only as a TRAINING weight, never as a feature. Never import
  likely-mislabel/diagnostic flags as features.
- Rescue-assist boost: `ovr_ship_scores.parquet` rescue_assist score (per-fold OOF CL weights;
  AP 0.2061 vs 0.1527, the only adopted OVR). Other OVR scores are rejected.
- Keep the existing submission as a fallback (`outputs/submission_baseline.csv`).
- FT/CT edge scores: work/features/pairwise_ship_scores.parquet; drop `split`,`score_source`,
  `domain`,`n_edges`; use FT/CT `{cls}_max`/`sum` as direct NaN-preserving features (or as
  override signals). Identity all-NaN: ignore. Rescue weak: tie-breaker only.

P0 — Nested per-class multipliers/thresholds + submission
1. Outer = C1 primary folds. For each outer fold, fit per-class multipliers w_c (argmax
   w_c * p_c) and optional per-class thresholds on the OTHER folds (inner split if needed),
   scoring macro-F1 on the held-out fold. Shrink multipliers toward 1.0 (e.g. log-space L2) to
   avoid rare-class overfit; discretize to a small grid or coordinate ascent with SEED=20261210.
2. Report standard argmax OOF macro-F1 (0.3791 ensemble-add base) vs nested-tuned OOF macro-F1, per-class F1,
   per-fold, and the chosen multipliers/thresholds with shrinkage. Use the clean-subset only as
   diagnostic, never for selection.
3. For the final test predictions: use the chosen multiplier rule (e.g. median across outer
   folds or fit on full OOF with the nested-selected shrinkage) and write a NEW
   outputs/submission.csv with all 15,000 ids and exact 18 labels. Validate rows/ids/labels/NaN.
   Keep the old submission backed up (outputs/submission_baseline.csv) for comparison.

P1 — Rare-class binary detectors (time-boxed)
- Train one-vs-rest LightGBM detectors (SEED=20261210, class-balanced, using the CONFLEARN
  soft_weight for training rows; protect rare classes) with FE1 features + FT/CT edge scores
  where relevant, OOF on C1 folds, for: identity_swap, rescue_assist, sanctions_tanker,
  gps_spoofing, mpa_fishing, unlicensed_fishing. Report AP/recall/precision at
  thresholds; only override the ensemble when a detector is demonstrably strong (AP/CI support).
- identity_swap: also try a standalone track-discontinuity score (same-time position/velocity
  jump + reciprocal continuation), no proximity requirement; if no positives separate, report
  not trainable.
- rescue_assist: tow heuristic + detector; weak tie-breaker only.

P2 — Pairwise consistency
- For high-confidence FT/CT pairs, enforce consistency from predicted scores only (both ships
  get the label if the pair score is high); never use labels. Re-validate the submission.

P3 — Saerens prior adjustment (optional)
- Estimate BB class priors from unlabelled features only (no test labels/leaderboard); document
  label-shift assumption; apply only if it improves nested OOF or is neutral with a principled
  prior. Otherwise skip.

DOC FIXES (fold in)
- ENSEMBLE W1: add PAIRWISE ten-artifact md5 table or correct §6.1.
- ENSEMBLE N1: member/metric two-run md5 table or state baseline-match evidence.
- G8 W1: add inner-validation early-stop caveat to Stage 2 table (no need to rerun).
- G8 N1: record Stage 2 metric hashes or state evidence.
- PAIRWISE W1: record edge/scores/metrics two-run md5s or state external verification.
- CONFLEARN N1: record the two-run md5 table for cleaned labels/likely table/diagnostics/metrics/
  OOF/test parquets, or state input md5s + 5.0e-9 baseline are the evidence.
- CATBOOST-OVR review fixes: dedupe catboost_fold_metrics.csv reference rows; use the actual
  ensemble_add_weighted_* paths; fix the ap_edge_score_only sentence (identity/rescue values,
  other four blank); clarify identity_swap is OVR-inseparable only; commit or remove
  ovr_metrics.py; optionally rerun OVR twice for determinism (or state seed-only).

DELIVERABLES
- work/scripts/section5_tune.py (+ rare detector script if separate), metrics CSVs, tuned
  probabilities/labels, work/reports/SECTION5_report.md (nested table, multipliers, detectors,
  consistency, submission validation, E1-E10, partial status), INDEX rows.
- outputs/submission.csv (new) + outputs/submission_baseline.csv (backup). Do not modify data
  files. Two-run deterministic for the P0 tuning.
- Commit code/report/small artifacts/submission; wake files gitignored; git status clean.

STRICT CONSTRAINTS
- Labels TRAIN-only for training/evaluation; nested tuning only; no label-derived features; no
  test/unlabelled labels; no sample_submission label values; no leaderboard/external/token.
- Pairwise/detector overrides from predicted probabilities only; no hand-labelling.
- No Group 8 raw features, no DROP features.

FINISH (exactly once): worker_done with nested OOF macro-F1, chosen multipliers, detector results,
and the new submission path/validation.
