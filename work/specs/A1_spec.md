COMPLETED TASK — retained as a record. Current authoritative plan: work/docs/DARKFLEET_PLAN_v2.md; mandatory constraints: work/docs/MANDATORY_SPEC_BLOCK.md.

Task A1 — Environment & Fast Parquet Pipeline: tooling setup only

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Python environment to use: /home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv
  (this venv already has pandas 3.1.2, numpy 2.5.1, pyarrow MISSING, lightgbm 4.7.0,
   xgboost 3.4.1, catboost 1.2.10, torch 2.15.0+cpu, scikit-learn 1.9.1, scipy 1.18.1;
   it has no pip module, so use uv)
uv executable: /home/linuxbrew/.linuxbrew/bin/uv

WHAT TO DO
1. Install exactly these five missing packages into that venv:
   /home/linuxbrew/.linuxbrew/bin/uv pip install --python "/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" pyarrow polars duckdb shapely optuna
   If the network or install fails, report the exact error text. Do NOT fall back to
   system python or another venv without saying so explicitly.
2. Verify imports and print versions of: pyarrow, polars, duckdb, shapely, optuna,
   pandas, lightgbm, xgboost, catboost, sklearn.
3. Read METADATA ONLY (no full scan, no pandas read_parquet) for these three files in
   the workspace: train_pings.parquet, unlabelled_pings.parquet, test_pings.parquet.
   Use pyarrow.parquet.ParquetFile(f) and print num_rows, num_row_groups and the
   schema field names/types for each. This confirms pyarrow can read them and records
   the true sizes for later planning. Do not materialise the ping tables.
4. Write a short report to work/reports/A1_env_report.md containing: the exact commands
   run, the full version output, the three parquet schemas + row counts, and the output
   of `git status --short` run in the workspace.

STRICT CONSTRAINTS
- Do NOT modify, move, rename or delete any *.parquet or *.csv file. Treat all data as read-only.
- Do NOT read train_labels.csv contents at all, do NOT compute any label statistics, and
  do NOT join labels to anything. Zero target leakage: this task is tooling only.
- Do NOT write model code, feature code, notebooks or submission files.
- Do NOT use external AIS data, look up any answers, or use any leaderboard feedback.
- Do NOT create files in the workspace root; the only file you write is the report in
  work/reports/A1_env_report.md.

EVIDENCE OF COMPLETION
Paste in your report: exact commands, import/version output, parquet row counts + schemas,
and git status (workspace must still be clean). A failed command is a valid result to
report verbatim — do not improvise around it.
