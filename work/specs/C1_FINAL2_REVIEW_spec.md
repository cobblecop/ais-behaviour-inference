Fresh-eyes diff review of C1-FINAL2 — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline 3573d1e (`git log --oneline 3573d1e..HEAD`, `git diff 3573d1e..HEAD`). Read work/specs/C1_FINAL2_spec.md, work/reports/C1_FINAL2_report.md, work/INDEX.md, work/docs/MANDATORY_SPEC_BLOCK.md, starter_notebook.ipynb, git status.

STRICT AUDIT (answer each explicitly):
1. INDEX: is the `work/specs/C1_FINAL_REVIEW_spec.md` row present? (This was the outstanding W1.)
2. Owner-guard wording: does MANDATORY_SPEC_BLOCK now state clearly that capped primary folds + guard masking are the BINDING DEFAULT, that the forced-owner variant is COMPARISON-ONLY and CURRENTLY UNSAFE (22,125-ship component, min class-per-fold 1, identity_swap/rescue_assist below 8), and that any alternative must be demonstrated safe before use? Could a worker still misread it as permission to model on the forced-owner folds?
3. Optional starter-notebook comment: if added, does it say provided boilerplate / seed-0 not reusable / project seed 20261210, and is the notebook still valid JSON?
4. Any label file opened, label statistic computed, data file modified, model trained, submission written, or external data/leaderboard/token used? Any positive is a BLOCKER.
5. Data integrity: md5s match the A1 baseline; no *.parquet/*.csv modified.
6. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty?
7. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from <TERMINAL_HANDLE_FROM_YOUR_DISPATCH_OR_WAKE_MESSAGE> --type worker_done --subject "C1-FINAL2 fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local

Note: Orca reassigns the `--from term_...` handle per dispatch, so it is NEVER hard-coded in a
spec. Always take the handle from the dispatch/wake message that delivered this task. The same
rule applies to every future review spec.
