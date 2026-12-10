You are a dispatched Orca worker. Task ID: task_5ca3f3bbe197; dispatch ID: ctx_3080e6a1f23a. Execute the A2 task in work/specs/A2_spec.md NOW with your tools (read it if needed). Read the authoritative plan work/docs/DARKFLEET_PLAN_v2.md first. Do not poll or wait.

Reminder of the hard rules: do NOT open train_labels.csv, no label statistics, no joining labels to anything; do NOT modify any *.parquet or *.csv; no model/feature/submission code; no leaderboard or external data; never handle the Kaggle token. All side-table audits must be as-of (E1). Write your report to work/reports/A2_report.md.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "A2 EDA + leakage-safe foundation complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id task_5ca3f3bbe197 --dispatch-id ctx_3080e6a1f23a --outcome succeeded --report-path work/reports/A2_report.md --environment local
Use --outcome failed only if you could not finish; a failed command is a valid result to report verbatim.
