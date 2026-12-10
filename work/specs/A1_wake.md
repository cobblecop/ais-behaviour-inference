You are a dispatched Orca worker. Your task ID is task_3934a4781b81 and dispatch ID ctx_56299d2efb82. Execute the task below NOW with your tools. When done, finish with exactly one worker_done message (see below). Do not poll or wait.

TASK
Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Python environment to use: /home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv
  (this venv already has pandas 3.1.2, numpy 2.5.1, lightgbm 4.7.0, xgboost 3.4.1,
   catboost 1.2.10, torch 2.15.0+cpu, scikit-learn 1.9.1, scipy 1.18.1; pyarrow, polars,
   duckdb, shapely, optuna are MISSING; it has no pip module, so use uv)
uv executable: /home/linuxbrew/.linuxbrew/bin/uv

1. Install exactly the five missing packages:
   /home/linuxbrew/.linuxbrew/bin/uv pip install --python "/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" pyarrow polars duckdb shapely optuna
   If install fails, report the exact error; do not silently switch pythons/venvs.
2. Verify imports and print versions of: pyarrow, polars, duckdb, shapely, optuna, pandas,
   lightgbm, xgboost, catboost, sklearn.
3. Read METADATA ONLY (no full scan, no pandas read_parquet) for train_pings.parquet,
   unlabelled_pings.parquet, test_pings.parquet in the workspace. Use
   pyarrow.parquet.ParquetFile(f) and print num_rows, num_row_groups and schema for each.
4. Write a short report to work/reports/A1_env_report.md with exact commands, version
   output, the three parquet schemas + row counts, and `git status --short` from the workspace.

STRICT CONSTRAINTS
- Do NOT modify, move, rename or delete any *.parquet or *.csv file. Data is read-only.
- Do NOT read train_labels.csv contents, compute label statistics, or join labels to
  anything. Zero target leakage: this task is tooling only.
- Do NOT write model code, feature code, notebooks or submission files.
- Do NOT use external AIS data, look up answers, or use leaderboard feedback.
- The only file you write is work/reports/A1_env_report.md.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "A1 tooling setup complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id task_3934a4781b81 --dispatch-id ctx_56299d2efb82 --outcome succeeded --report-path work/reports/A1_env_report.md --environment local
Use --outcome failed only if you could not finish. A failed command is a valid result to report verbatim.
