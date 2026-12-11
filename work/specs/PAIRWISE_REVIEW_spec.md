Fresh-eyes diff review of PAIRWISE — read-only, strict pair-label/leakage audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: the PAIRWISE commit(s) (`git log --oneline 1c10f4b..HEAD`, `git diff 1c10f4b..HEAD`). Read work/specs/PAIRWISE_spec.md, work/reports/PAIRWISE_report.md, work/scripts/pairwise_detectors.py, edge dataset/schema, per-ship score outputs, OOF metrics, work/INDEX.md, git status.

STRICT AUDIT:
1. Labels: TRAIN-only targets/evaluation; partner labels NEVER features; no label-derived features/priors/thresholds; no test hand-labelling; no sample_submission/leaderboard/external/token; no data modification.
2. Edge dataset is label-free (features from pings/registry/Group6 only); labels attached only as targets for training; no test/unlabelled labels.
3. Fold safety: C1 encounter/owner groups keep both endpoints of a pair in the same fold; no pair split across train/validation; group-aware OOF; no in-sample predictions.
4. Detectors: identity_swap stitch, rescue_assist tow, 4-class edge model — class-balanced lightgbm, SEED=20261210, honest per-class precision/recall/AP at thresholds; label-noise caveat; reciprocity from predictions only.
5. Outputs: per-ship scores for train/unlabelled/test, no labels/keys leaking into features, NaN/no-imputation policy; score distributions and coverage reported.
6. Doc corrections: G6_ABLATION §10.1 17,407→34,733 (total 102,278); FE2 degeneracy `!=0` vs code `>0` resolved (code changed or text corrected).
7. Determinism: two-run byte-identical edge scores/metrics; hashes recorded; large artifacts gitignored/documented.
8. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status clean. Anything else wrong or out of place (e.g., partner-label leakage, overly optimistic metrics)?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
