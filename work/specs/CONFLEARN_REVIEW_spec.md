Fresh-eyes diff review of CONFLEARN — read-only, strict noise-cleaning/OOF audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: the CONFLEARN commit(s) after the G8 commit (`git log --oneline -5`; diff the appropriate range). Read work/specs/CONFLEARN_spec.md, work/reports/CONFLEARN_report.md, work/scripts/conflearn.py, cleaned labels/weights artifacts, nested metrics, work/INDEX.md, git status.

STRICT AUDIT:
1. Labels TRAIN-only; cleaning of TRAIN targets only; no label-derived features; no test/unlabelled labels; no sample_submission/leaderboard/external/token; no data modification.
2. Confident Learning implementation: confident joint/per-class thresholds, class-conditional noise rates, per-sample label quality; diagnostics marked train-only; likely-mislabel table not importable as features.
3. Nested protocol: for each outer C1 fold, CL estimation uses only other folds' OOF predictions/labels; training folds cleaned/downweighted; evaluation on the held-out ORIGINAL labels; no in-sample cleaning; rare classes protected (identity_swap/rescue_assist/<150 not deleted without waiver; deletion cap <=15%).
4. Variants: baseline vs hard deletion vs soft weights (at least two), standard+clean-subset macro-F1, per-class, bootstrap 1,000 seed 20261210; selection on standard nested OOF only; honest recommendation.
5. No test submission change; no Group 8/DROP features; two-run deterministic CL diagnostics/metrics; hashes.
6. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status clean. Anything else wrong or out of place (e.g., cleaning leaking validation labels, deleting rare classes, selecting on clean subset)?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
