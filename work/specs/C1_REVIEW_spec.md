Fresh-eyes diff review of C1 — read-only, validation-leakage audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline 5ccb828 (`git log --oneline 5ccb828..HEAD`, `git diff 5ccb828..HEAD`). Read work/specs/C1_spec.md, work/reports/C1_report.md, work/scripts/c1_make_folds.py, fold assignment files, raw audit outputs, work/INDEX.md, work/audit/E10_waivers.md, git status.

STRICT AUDIT (answer each explicitly):
1. Labels used ONLY to stratify fold assignment on TRAIN ships: verify no label statistic is exported, and no label value appears in any feature/model/prediction/test path. Any label-derived feature or exported label column is a BLOCKER.
2. Do the saved fold files contain ONLY ship_id/fold/split_type (no label column)? Confirm they are a partition of the 25k train ships.
3. Is the primary CV exactly StratifiedGroupKFold(5, shuffle, random_state=20261210), groups = encounter/owner connected components, y = train label for stratification only? Confirm no random split is used and that the project seed 20261210 (never 42) is used throughout.
4. Are encounter pairs kept in the same fold? Independently check using the LABEL-FREE episode table; verify no edge crosses folds, and that giant components were capped with pair-level fallback (log the grouping and component-size distribution). Note the label-free CSV must be regenerated/asserted, not the diagnostic label file.
5. Are per-fold class counts audited, with the documented rare-class fallback (3 folds or repeated StratifiedGroupKFold) applied only where needed? Are the leave-one-region-out and temporal-holdout splits present and sensible?
6. Is the design deterministic (two runs byte-identical) with seeded splits and sorted output?
7. Are the B4-FIX notes folded in: B4_report §6 rescue counts tug 9 both sides; INDEX B4_FIX_REVIEW_spec row; quick-file smoke-artifact note; dedup closest-approach caveat; A3/A4 regenerate-and-assert requirement?
8. Data integrity: md5s match the A1 baseline; no *.parquet/*.csv modified; no sample_submission/leaderboard/token. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty? Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "C1 fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
