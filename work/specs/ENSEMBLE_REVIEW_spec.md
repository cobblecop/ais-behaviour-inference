Fresh-eyes diff review of ENSEMBLE — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: the ENSEMBLE commit(s) after the G8/PAIRWISE commits (locate HEAD and diff). Read work/specs/ENSEMBLE_spec.md, work/reports/ENSEMBLE_report.md, work/scripts/ensemble_consolidate.py, saved OOF/test ensemble probabilities schema, manifest/hashes, metrics, INDEX, git status.

STRICT AUDIT:
1. Labels TRAIN-only; OOF strictly out-of-fold on C1; no test labels; no label-derived features; edge scores are predictions; no sample_submission/leaderboard/external/token; no data modification.
2. Ensemble combinations evaluated correctly; nested weight optimization fits only inner folds (no tuning on the full OOF); bootstrap uses seed 20261210; chosen ensemble justified by robustness, not overfit.
3. Edge-score fusion: split/score_source/domain dropped; identity_swap all-NaN ignored; rescue weak only; small stacker nested OOF; edge scores not labels; no leakage.
4. Reference reproduces (ensemble 0.3379, LGBM-A 0.3294); per-class/per-fold consistent; frozen OOF/test artifacts have correct shapes (25,000x18 / 15,000x18), ship_id/fold metadata, hashes recorded.
5. PAIRWISE review items fixed: md5 table, key-drop documentation, RELATIVISE NaN→0.0 convention, all-NaN identity_swap columns.
6. Determinism: two-run byte-identical; hashes; no test labels.
7. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status clean. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
