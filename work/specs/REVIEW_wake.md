You are the dispatched Orca reviewer. Task ID: task_a4ae7d122c80; dispatch ID: ctx_db3f77334cec. Execute the review NOW with read-only tools, then finish with exactly one worker_done. Do not poll or wait.

The full plan under review is in work/specs/REVIEW_spec.md — read that file first. Your deliverable stays exactly as specified there: BLOCKER / WARNING / NOTE findings with exact section references and concrete fixes, plus a verdict and top-3 changes. Do NOT modify any file, do NOT train anything, do NOT write a submission.

CONTEXT ADDED SINCE THE SPEC WAS WRITTEN (A1 has now completed):
- work/reports/A1_env_report.md is A1's report. Read it and include a short check of it in your review: confirm it did not open train_labels.csv or modify data, and flag anything wrong/out of place in it.
- A1 verified with metadata-only reads: train_pings 4,538,039 rows / 10 row groups; unlabelled_pings 3,171,783 / 7; test_pings 1,898,423 / 4; all three share one identical 25-column schema (ship_id, ts int64, lat, lon, sog, cog, heading int16, rot int16, nav_status int8, draught, msg_type int8, receiver, rssi, ais_class, dim_bow, dim_stern, destination, wind_speed, wave_height, current_speed, current_dir, depth_m, dist_shore_km, is_night int8, firmware). Total 9,608,245 ping rows. ts epoch unit still unconfirmed.
- Env versions: pyarrow 26.0.1, polars 2.2.0, duckdb 2.0.1, shapely 2.2.0, optuna 5.1.0, pandas 3.1.2, numpy 2.5.5 (spec claimed 2.5.1), scipy 1.18.1, torch 2.15.0+cpu (CUDA unavailable locally), lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, sklearn 1.9.1.
- The workspace git branch `master` has NO commits; all data files are untracked. There is a stray untracked file literally named `-l`. Flag these if they affect reproducibility.
- NEW: the user has a Kaggle token for GPU access. Factor this into your feasibility findings (the PyTorch CNN/BiGRU + attention and masked-ping autoencoder can train on Kaggle GPU), but keep the leakage rules strict: no external AIS or labelled data, no internet lookup of answers, no public upload of challenge data, no pretrained models trained on external AIS data, and the Kaggle notebook must be part of the reproducible deliverable. Do NOT ask for or handle the token itself.

FINISH (exactly once, after the review):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "Fresh-eyes plan review + leakage audit complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id task_a4ae7d122c80 --dispatch-id ctx_db3f77334cec --outcome succeeded --environment local
Use --outcome failed only if you could not finish. A review that finds BLOCKERs is still outcome=succeeded (report them in the body).
