Fresh-eyes diff review of C1-FINAL — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline f3bcd1f (`git log --oneline f3bcd1f..HEAD`, `git diff f3bcd1f..HEAD`). Read work/specs/C1_FINAL_spec.md, work/reports/C1_FINAL_report.md, C1_report.md, B3_report.md, work/scripts/c1_make_folds.py, a2_part5b_adv.py, fold files incl. c1_folds_primary_forcedowner.csv, work/INDEX.md, work/docs/MANDATORY_SPEC_BLOCK.md, starter_notebook.ipynb, git status.

STRICT AUDIT (answer each explicitly):
1. PROJECT SEED: repo-wide grep for active `random_state=42`, `seed=42`, `random_state=0`, `seed=0`. No active script may retain 42/0; B3_report §3 current methodology must now say 20261210; historical mentions must be marked superseded.
2. Is B3_report §3's current-methodology sentence corrected to 20261210 (and CV seed), with historical note only for old outputs?
3. INDEX: does it now include C1_FIX_REVIEW_spec and C1-FINAL rows?
4. Does MANDATORY_SPEC_BLOCK carry the binding owner-guard line (ships in c1_owner_fold_guard.csv must not use owner-derived features unless a forced-owner variant is compared)?
5. Forced-owner variant: is c1_folds_primary_forcedowner.csv label-free (ship_id/fold/split_type only), seeded 20261210, a valid 25k partition, and does the report give component sizes and per-fold class counts with a clear recommendation? Are the validated primary folds unchanged?
6. starter_notebook.ipynb marked as provided/starter-only with seed-0 not reusable? a2_part5b_adv.py ROOT path fixed and output byte-identical?
7. Label safety: labels train-only for fold stratification; no label column in fold/guard/variant files; no label-derived feature/model/test path; diagnostic label-tagged episode file not imported.
8. Data integrity: md5s match A1 baseline; no *.parquet/*.csv modified; no sample_submission/leaderboard/token. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "C1-FINAL fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
