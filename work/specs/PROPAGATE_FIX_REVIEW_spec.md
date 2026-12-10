Fresh-eyes review of PROPAGATE-FIX — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Targets: work/specs/PROPAGATE_FIX_spec.md, work/reports/PROPAGATE_FIX_report.md, work/docs/DARKFLEET_PLAN_v2.md, work/docs/MANDATORY_SPEC_BLOCK.md, README.md, work/audit/E10_waivers.md, work/reports/A2_report.md, work/INDEX.md, git log/status, and the work/ tree.

STRICT AUDIT (answer each explicitly):
1. Did PROPAGATE-FIX open train_labels.csv or compute any label statistic? Any label use is a BLOCKER.
2. Were any *.parquet/*.csv data files modified? Verify md5s against the A1 baseline in work/reports/A1_env_report.md.
3. Is the STRICT rule now present in ALL five surfaces — plan §0 E1 (~line 11), plan feature group 5 (~line 72), MANDATORY_SPEC_BLOCK (~line 8), README (~line 83), E10_waivers (~line 61)? Grep for any remaining loose `registry_history date < track_start` or `82/21/24` presented as the enforced rule. Confirm the strict rule is `date < date(track_start)` in UTC with 84/21/24 excluded (2/0/0 same-day, 82/21/24 later-day) and the loose note says 82/21/24.
4. Is UTC pinned in the SQL (`AT TIME ZONE 'UTC'`) and the pandas equivalent documented (`utc=True`, `tz_convert('UTC')`, `normalize()`)? Could any non-UTC session still shift a day?
5. Is A2_report's registry table switched to strict counts, and work/INDEX.md updated with all DOC-FIX/PROPAGATE-FIX artifacts and the new plan status, with no /tmp authoritative paths?
6. Is git status clean with all wake/spec files committed, no raw data, credentials, token or .venv tracked, and only the expected new commits since bd3376c?
7. Any other wrong/out-of-place item that would make A3 unsafe — stale contradictions, broken paths, unlogged deviations?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "PROPAGATE-FIX fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
