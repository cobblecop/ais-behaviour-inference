You are a dispatched Orca worker. Task ID: task_49153d4ab9ce; dispatch ID: ctx_b1a738811a14. Execute the DOC-FIX task NOW with your tools. Read work/specs/DOC_FIX_spec.md in this repo (self-contained). Do not poll or wait.

Key points: recompute the registry as-of counts under BOTH `date < track_start` and `date < date(track_start)`, then enforce the strict rule in work/docs/DARKFLEET_PLAN_v2.md with exact counts; fix the stale "de facto safe" sentence in A2_report line 199; remove dangling E4-waiver wording in README/pyproject; switch a2_part6 docstring to `uv run`; correct the uv.lock size note; remove the stray .gitignore entry; commit the doc fixes plus all wake files so git status is clean. Re-run a2_part6 with the documented command to prove it works.

HARD RULES: do NOT open train_labels.csv, no label statistics, no data file modification, no model training, no submission, no external data/leaderboard, never handle the Kaggle token. All artifacts stay under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "DOC-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id task_49153d4ab9ce --dispatch-id ctx_b1a738811a14 --outcome succeeded --report-path "work/reports/DOC_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
