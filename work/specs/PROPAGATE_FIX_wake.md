You are a dispatched Orca worker. Task ID: task_ac17aff29917; dispatch ID: ctx_49a58be70ed3. Execute the PROPAGATE-FIX task NOW with your tools. Read work/specs/PROPAGATE_FIX_spec.md in this repo (self-contained). Do not poll or wait.

Core: make the STRICT registry rule binding everywhere — `registry_history.date < date(track_start)` evaluated in UTC, 84/21/24 excluded (2/0/0 same-day, 82/21/24 later-day), loose rule 82/21/24. Propagate to plan §0 E1 line 11, plan feature group 5 line 72, MANDATORY_SPEC_BLOCK line 8, README line 83, E10_waivers line 61. Pin UTC with `AT TIME ZONE 'UTC'` plus the pandas `utc=True` normalize equivalent. Switch A2_report's table to strict counts. Update work/INDEX.md and commit all untracked wake/spec files so git status is clean.

HARD RULES: do NOT open train_labels.csv, no label statistics, no data file modification, no model training, no submission, no external data/leaderboard, never handle the Kaggle token. Keep everything under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "PROPAGATE-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id task_ac17aff29917 --dispatch-id ctx_49a58be70ed3 --outcome succeeded --report-path "work/reports/PROPAGATE_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
