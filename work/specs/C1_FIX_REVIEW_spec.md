Fresh-eyes diff review of C1-FIX — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline b7b3b93 (`git log --oneline b7b3b93..HEAD`, `git diff b7b3b93..HEAD`). Read work/specs/C1_FIX_spec.md, work/reports/C1_FIX_report.md, C1_report.md, work/scripts/c1_make_folds.py, b3_domain_shift.py, a2_part5b_adv.py, fold files + c1_owner_fold_guard.csv, work/INDEX.md, work/docs/MANDATORY_SPEC_BLOCK.md, work/docs/DARKFLEET_PLAN_v2.md, git status.

STRICT AUDIT (answer each explicitly):
1. PROJECT SEED: grep the WHOLE repo (active scripts and new outputs) for `random_state=42`, `seed=42`, `random_state=0`, `seed=0`. No active script may retain 42/0; historical report/spec mentions must be explicitly marked superseded by 20261210. Any active residual is a BLOCKER for the stated project policy.
2. Owner guard: does work/reports/c1_owner_fold_guard.csv list the 182 multi-fold owners (ship_id/owner_id/fold, label-free)? Is the E2 binding policy explicit (no owner-derived features for those ships, or forced-owner fold variant + comparison) in the plan and C1 report?
3. Circular current: does region clustering use sin/cos (or circular mean) of current_dir instead of a linear mean? Were the region fold files regenerated, and are primary folds unchanged?
4. Did b3_domain_shift.py get re-run at 20261210 with regenerated outputs/report, and are two runs byte-identical? Did a2_part5b_adv.py get re-seeded or explicitly marked historical?
5. Label safety: labels still train-only for fold stratification; no label column in fold/guard files; no label-derived feature/model/test path; diagnostic label-tagged episode file not imported.
6. INDEX has all C1/C1-FIX artifact rows including the three fold CSVs and owner guard; W-C1-1/temporal-straddle/OOD notes present.
7. Data integrity: md5s match A1 baseline; no *.parquet/*.csv modified; no sample_submission/leaderboard/token. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once):
orca orchestration send --from term_a7e17ff4-e0c8-4c56-b5fb-382a67797399 --type worker_done --subject "C1-FIX fresh-eyes review complete" --body "<3 sentences: what you reviewed, what you found, verdict>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --environment local
