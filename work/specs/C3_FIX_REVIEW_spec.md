Fresh-eyes diff review of C3-FIX — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: git DIFF after baseline 6b4c5ee (`git log --oneline 6b4c5ee..HEAD`, `git diff 6b4c5ee..HEAD`). Read work/specs/C3_FIX_spec.md, work/reports/C3_FIX_report.md, C3_report.md, work/scripts/c3_noisy_eval.py, c3_* outputs, work/INDEX.md, git status.

STRICT AUDIT:
1. Labels remain TRAIN-only targets/evaluation; no label-derived features/model inputs; no test hand-labelling; no sample_submission/leaderboard/external/token. Any violation is a BLOCKER.
2. Is `SEED + 1` fully gone, with SEED=20261210 for every model and diversity from hyperparameters? Re-run twice in /tmp/opencode scratch and confirm byte-identical.
3. XGBoost categorical handling: are flag_code/vessel_type_code now encoded (all 36 features) or explicitly disclosed as a 34/36 drop? Are regenerated metrics consistent with the report?
4. Clean-subset discipline unchanged: selection only on standard OOF macro-F1; clean subset never used for tuning/training/weights/thresholds.
5. OOF discipline and C1 folds unchanged; C2 manifest gating unchanged (no DROP, no owner features).
6. Metrics plausible and internally consistent after regeneration; report claims match saved output.
7. Data integrity: md5s match A1 baseline; no data file modified. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status empty.
8. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
