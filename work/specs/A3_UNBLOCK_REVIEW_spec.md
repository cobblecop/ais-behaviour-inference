Fresh-eyes review of A3-UNBLOCK — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Targets: work/specs/A3_UNBLOCK_spec.md, work/reports/A3_UNBLOCK_report.md, work/docs/DARKFLEET_PLAN_v2.md, work/docs/MANDATORY_SPEC_BLOCK.md, work/reports/PROPAGATE_FIX_report.md, work/specs/PROPAGATE_FIX_spec.md, work/specs/A2_spec.md, work/specs/A2_FIX_spec.md, work/specs/DOC_FIX_spec.md, work/reports/A2_FIX_report.md, work/INDEX.md, work/scripts/check_utc_date_boundary.py + output, .gitignore, git log/status, and the work/ tree.

STRICT AUDIT (answer each explicitly):
1. Did A3-UNBLOCK open train_labels.csv or compute any label statistic? Any label use is a BLOCKER.
2. Were any *.parquet/*.csv data files modified? Verify md5s against the A1 baseline in work/reports/A1_env_report.md.
3. Is the broken pandas expression GONE from all four documented locations, replaced by the Series-safe `pd.to_datetime(ts, unit='s', utc=True).dt.normalize()` (or `.dt.tz_convert('UTC').dt.normalize()`)? Does work/scripts/check_utc_date_boundary.py actually run and assert strict 84/21/24 (loose 82/21/24) without reading labels? Run it yourself to confirm.
4. Do A2_spec.md, A2_FIX_spec.md and DOC_FIX_spec.md each carry a clear SUPERSEDED banner pointing to work/docs/MANDATORY_SPEC_BLOCK.md (strict UTC 84/21/24)? Is A2_FIX_report's loose 82/21/24 marked superseded?
5. Is the wake-file policy actually effective: `work/specs/*_wake.md` in .gitignore, INDEX rows for wakes removed, PROPAGATE_FIX_report line 110 softened, and `git status --short` genuinely clean with no untracked wake files? No raw data, credentials, token or .venv tracked?
6. Is work/INDEX.md line 24's A2-report status updated to "A2-FIX + DOC-FIX + PROPAGATE-FIX + A3-UNBLOCK", with no authoritative /tmp paths?
7. Any other wrong/out-of-place item that would make A3 unsafe — stale contradictions, broken paths, unlogged deviations?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "A3-UNBLOCK fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
