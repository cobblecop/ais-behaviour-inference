Fresh-eyes diff review of C3 — read-only, strict noisy-label/OOF audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline c7745ba (`git log --oneline c7745ba..HEAD`, `git diff c7745ba..HEAD`). Read work/specs/C3_spec.md, work/reports/C3_report.md, work/scripts/c3_noisy_eval.py, work/reports/c3_* outputs + likely-mislabel diagnostic CSV, work/scripts/c2_adversarial_validation.py (cosmetic fix), work/INDEX.md, git status.

STRICT AUDIT (answer each explicitly):
1. Label scope: labels are used ONLY as train targets and for evaluation. Verify NO label-derived value enters any feature, model input, prediction rule, clean-subset membership used for training/tuning, or test path. No test hand-labelling, no sample_submission/leaderboard/token. Any violation is a BLOCKER.
2. OOF discipline: every train ship's prediction comes from a model trained on C1 folds that exclude that ship; no in-sample predictions; the clean subset is defined from OOF probabilities, not in-sample ones.
3. Clean-subset misuse: the clean subset must be DIAGNOSTIC ONLY — confirm it is not used for model selection, tuning, weighting, training or thresholds. The two-setting comparison must select on standard OOF macro-F1, with clean-subset metrics reported alongside.
4. Folds: does the harness consume `c1_folds_primary.csv` (StratifiedGroupKFold groups, no random splits) and exclude/mask owner-derived features per `c1_owner_fold_guard.csv`?
5. Manifest adherence: only KEEP + per-fold/per-sea RELATIVISE features used; no DROP features (raw lat/lon, raw IDs, raw weather, month/day, owner_fleet_size, is_imo); sentinels masked; duplicates aggregated.
6. Metrics plausibility: standard OOF macro-F1, per-class table, clean-subset macro-F1 at 0.5/0.7/0.8 with subset sizes, confident-learning noise estimate, and likely-mislabel CSV (train-only, diagnostic-marked). Re-run in /tmp/opencode scratch twice if feasible and confirm byte-identical.
7. Cosmetic C2 fix: frac_in_mpa removed from ALREADY_RELATIVE; outputs unchanged as expected.
8. Data integrity: md5s match A1 baseline; no *.parquet/*.csv modified. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review (Orca reassigns handles).
