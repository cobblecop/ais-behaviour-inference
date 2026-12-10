Fresh-eyes review of A2-FIX + repo structure — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code or a submission. Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2.

Targets: work/specs/A2_FIX_spec.md, work/reports/A2_FIX_report.md, work/reports/A2_report.md (corrected), work/docs/DARKFLEET_PLAN_v2.md, work/audit/E10_waivers.md, work/scripts/a2_part6_sectors_licences.py, work/reports/a2_part6_output.txt, work/INDEX.md, .gitignore, pyproject.toml, uv.lock, README.md, git log/status, and the full work/ tree. Compare against /tmp/opencode originals only as stale references.

STRICT AUDIT (answer each explicitly):
1. Did the fix task open train_labels.csv or use any label statistic? Verify by grepping new scripts/reports and checking the report's E1-E10 log. Any label use is a BLOCKER.
2. Were any *.parquet/*.csv data files modified? Compare md5s against the A1 baseline in work/reports/A1_env_report.md (copied from work/reports/A1_env_report.md).
3. Are the corrected numbers right? Independently recompute the licence dialect buckets (expected 48,314 present; absent 4,645 = 400 AS-dash + 481 BB-dash + 1,611 AS out-of-grid + 2,153 BB out-of-grid = 8.77%) and the per-split sector coverage (train 19.2% out; test 16.19%; unlabelled 16.25%, lat AND lon rule). Does a2_part6 reproduce them?
4. Was the false "registry_history de facto safe" claim removed from work/docs/DARKFLEET_PLAN_v2.md, replaced with the 82/21/24 post-track findings, and were date ranges corrected to 08-30 / 11-29 / 11-29? Are all /tmp/opencode path references rewritten to work/...?
5. Is the E10 waiver correct: label-free diagnostic LightGBM logged, 12 aggregates marked diagnostic-only, A3/A4 forbidden to import them, sample_submission placeholder read disclosed?
6. Is the repo properly structured and durable: work/specs|reports|scripts|logs|docs|audit present, INDEX.md authoritative, /tmp copies marked stale; .gitignore excludes raw data, .venv, kaggle.json; pyproject.toml + uv.lock pin versions; README documents reproduction; exactly ONE commit with no data files or credentials committed; git status sane?
7. Any remaining wrong/out-of-place item: stale contradictions, missing files, broken paths, unlogged deviations, token leakage, or anything that would make A3 unsafe?

DELIVERABLE
Return BLOCKER / WARNING / NOTE findings with exact file references and concrete fixes, then a verdict (safe / conditional / unsafe) and the top 3 required changes. A review that finds problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "A2-FIX fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
