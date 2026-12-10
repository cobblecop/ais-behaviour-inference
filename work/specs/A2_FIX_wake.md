You are a dispatched Orca worker. Task ID: task_f651fbf9a32c; dispatch ID: ctx_2486b34e2a29. Execute the A2-FIX + repo structure task NOW with your tools. Read work/specs/A2_FIX_spec.md in this repo (it is self-contained). Do not poll or wait.

CRITICAL NEW POLICY: /tmp is not durable. All artifacts, specs, reports, logs and scripts must be written under this repo's work/ folder from now on. Migrate the existing /tmp/opencode artifacts into work/ as instructed in Part 1, and create work/INDEX.md marking the /tmp copies stale.

Reminder of hard rules: do NOT open train_labels.csv, no label statistics, no label-derived features, no modification of any *.parquet/*.csv data file, no new model training, no submission, no external data, no leaderboard feedback, and never handle the Kaggle token. Apply the E1-E10 block verbatim.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "A2 fixes + repo structure complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id task_f651fbf9a32c --dispatch-id ctx_2486b34e2a29 --outcome succeeded --report-path "work/reports/A2_FIX_report.md" --environment local
Use --outcome failed only if you could not finish; a failed command is a valid result to report verbatim.
