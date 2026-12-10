SEED CHANGE — re-sent C1 task (supersedes the seed-42 wording in your current turn)

The project-wide seed is now **20261210** (the Round 2 start date). Use SEED=20261210 for every split, model, resampling and bootstrap (numpy, sklearn, LightGBM, XGBoost, CatBoost, torch). **Never use 42 or any other seed anywhere in this project.**

Action:
1. Stop any in-progress work based on seed 42. Re-read the updated work/specs/C1_spec.md (it now carries the binding PROJECT SEED POLICY).
2. If you already emitted fold files, split assignments, or logs with seed 42, regenerate them with 20261210 so all outputs are consistent.
3. Record SEED=20261210 in work/docs/MANDATORY_SPEC_BLOCK.md and work/docs/DARKFLEET_PLAN_v2.md (one binding line: project seed 20261210 for all splits/models, never 42).
4. Complete the rest of C1 exactly as specified: StratifiedGroupKFold(5, shuffle, random_state=20261210), groups = encounter+owner connected components (capped, pair-level fallback), train labels only for fold stratification (W-C1-1 waiver), per-fold class audit + rare-class fallback, leave-one-region-out and temporal-holdout splits, label-free fold files (ship_id/fold/split_type only), no encounter pair split across folds, two consecutive runs byte-identical, plus the folded B4-FIX notes.
5. Keep labels train-only/diagnostic; no label-derived feature/model/test path; do not import the diagnostic label-tagged episode file; no data modification; no external data/leaderboard/token.

Task ID: task_795ef3d03984; dispatch ID: ctx_11561456d523. Finish with one worker_done as before, reporting that seed 20261210 is used everywhere and that no seed-42 artifacts remain.
