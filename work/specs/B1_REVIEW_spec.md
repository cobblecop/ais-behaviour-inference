Fresh-eyes review of B1 (ping-level quality & physics audit) — read-only, diff-focused

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the Kaggle token.

Review target: the git DIFF introduced after baseline commit 64b6c8e (base = 64b6c8e). Use
`git log --oneline 64b6c8e..HEAD`, `git diff --stat 64b6c8e..HEAD`, `git diff 64b6c8e..HEAD`, and
`git show <new commits>`. Also read work/specs/B1_spec.md, work/reports/B1_report.md,
work/scripts/b1_ping_quality.py, work/reports/b1_*_output.txt, work/INDEX.md, README.md,
work/reports/A3_UNBLOCK_report.md, and git status.

STRICT LEAKAGE / CORRECTNESS AUDIT (answer each explicitly):
1. Does ANY new script, report or diff line read train_labels.csv, compute label statistics,
   use sample_submission label values, leaderboard feedback, external AIS data or the Kaggle
   token? Grep the entire diff. Any positive is a BLOCKER.
2. Were any *.parquet/*.csv data files modified/deleted? Verify md5s against the A1 baseline in
   work/reports/A1_env_report.md.
3. Are B1's numbers plausible and internally consistent? Independently spot-check a sample:
   null/sentinel rates, exact-duplicate rate vs A2's 0.990%, GPS jitter distribution, dt quantiles
   by receiver, rssi-vs-shore correlation, implausible-jump fraction. Run the script yourself
   (`uv run work/scripts/b1_ping_quality.py`) if feasible and compare to its saved raw output.
4. Does B1 clearly state what it ADDS beyond A2 and RECONCILE any disagreements with A2 instead
   of silently overwriting A2 artifacts? Are all aggregates diagnostic-only (no production features)?
5. Are the housekeeping edits correct and complete: INDEX rows for the three A3_UNBLOCK artifacts
   and the check_utc_date_boundary script/output; "11 wake files" corrected to 12; README mentions
   `uv run work/scripts/check_utc_date_boundary.py`; no authoritative /tmp path?
6. Is the diff clean and minimal: no unrelated files, no credentials/token/.venv/raw data staged,
   wake files still gitignored and on disk, `git status --short` empty?
7. Anything else wrong or out of place: misstated physics, misleading conclusions, unlogged
   deviations from the spec, broken paths, or anything that makes B2 unsafe?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then a
verdict (safe / conditional / unsafe) and the top 3 required changes. A review finding problems
is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "B1 fresh-eyes diff review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
