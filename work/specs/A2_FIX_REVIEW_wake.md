You are a dispatched Orca reviewer. Task ID: task_ee08304fed87; dispatch ID: ctx_ec877499eba8. Execute the A2-FIX fresh-eyes review NOW with read-only tools, then finish with exactly one worker_done. Do not poll or wait.

Read work/specs/A2_FIX_REVIEW_spec.md in this repo for the full 7-point audit. Targets: work/reports/A2_FIX_report.md, the corrected work/reports/A2_report.md, work/docs/DARKFLEET_PLAN_v2.md, work/audit/E10_waivers.md, work/scripts/a2_part6_sectors_licences.py, work/reports/a2_part6_output.txt, work/INDEX.md, .gitignore, pyproject.toml, uv.lock, README.md, git log/status and the work/ tree. Originals in /tmp/opencode are stale references only.

STRICT: do not modify any file, do not train, do not write code/submissions, do not handle the Kaggle token. Answer all 7 audit questions explicitly, independently recompute the corrected licence/sector numbers, and verify data md5s against the A1 baseline. Return BLOCKER / WARNING / NOTE findings with concrete fixes and a verdict.

A2-FIX claims to verify: migration into work/ with INDEX.md; licence buckets 48,314 present + 4,645 absent (400 AS-dash, 481 BB-dash, 1,611 AS out-of-grid, 2,153 BB out-of-grid, 8.77%); sector out-of-grid train 19.19%, unlabelled 16.25%, test 16.19% (lat AND lon); plan claim removed and dates 08-30/11-29/11-29; E10 waiver logged; .gitignore, pyproject.toml, uv.lock, README, repo-local .venv via uv sync, ONE commit with no data/credentials, git status clean.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "A2-FIX fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id task_ee08304fed87 --dispatch-id ctx_ec877499eba8 --outcome succeeded --environment local
A review with findings is still outcome=succeeded; report them in the body.
