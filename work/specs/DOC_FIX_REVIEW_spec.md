Fresh-eyes review of DOC-FIX — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions/tokens.

Targets: work/specs/DOC_FIX_spec.md, work/reports/DOC_FIX_report.md, work/docs/DARKFLEET_PLAN_v2.md, work/reports/A2_report.md, work/audit/E10_waivers.md, README.md, pyproject.toml, .gitignore, work/scripts/a2_part6_sectors_licences.py, work/reports/A2_FIX_report.md, git log/status, and the work/ tree.

STRICT AUDIT (answer each explicitly):
1. Did DOC-FIX open train_labels.csv or compute any label statistic? Any label use is a BLOCKER.
2. Were any *.parquet/*.csv data files modified? Verify md5s against the A1 baseline in work/reports/A1_env_report.md.
3. Is the registry as-of wording now logically correct? Recompute both counts independently: `date < track_start` (same-day included) vs `date < date(track_start)` (same-day excluded), and verify the plan states the exact enforced comparison AND the matching counts (earlier at/after counts 82/21/24, with same-day rows separated).
4. Are the stale "de facto safe" sentence (A2_report ~line 199), the dangling E4-waiver references (README ~line 57, pyproject ~lines 31-33), the a2_part6 docstring command, the uv.lock size note (99,188 bytes ~97 KiB), and the stray .gitignore entry all actually fixed?
5. Does a2_part6 still reproduce the corrected numbers when run with the newly documented command (48,314 present / 4,645 absent; out-of-grid train 19.19%, unlabelled 16.25%, test 16.19%)?
6. Is git status clean, with the fixes and wake files committed, and no raw data, credentials, token or .venv tracked? Exactly one new commit?
7. Any other wrong/out-of-place item that would make A3 unsafe — stale contradictions, broken paths, unlogged deviations?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "DOC-FIX fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
