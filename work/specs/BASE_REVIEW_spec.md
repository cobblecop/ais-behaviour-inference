Fresh-eyes diff review of BASE — read-only, strict leakage/submission audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline cf75fe9 (`git log --oneline cf75fe9..HEAD`, `git diff cf75fe9..HEAD`). Read work/specs/BASE_spec.md, work/reports/BASELINE_report.md, work/scripts/baseline_model.py, outputs/submission.csv, OOF/test prediction artifacts (schema/metadata as needed), work/INDEX.md, git status.

STRICT AUDIT (answer each explicitly):
1. Label scope: labels used ONLY as training targets/evaluation on train ships. No label-derived features/priors/thresholds; no test labels (none exist); no hand-labelling; no sample_submission label values (IDs only), no leaderboard/external/token. Any violation is a BLOCKER.
2. OOF discipline: each train ship's OOF prediction comes from a model trained on the C1 folds excluding that ship; no in-sample predictions; standard OOF macro-F1 computed correctly.
3. Folds/gating: uses `c1_folds_primary.csv` exactly (no random split); only KEEP features + RELATIVISE via `fold_relativise()` (AS stats per training fold, BB label-free pool); NO DROP features; owner guard respected (NaN + availability flag, no imputation).
4. Clean subset: used only as diagnostic; model/feature selection on standard OOF macro-F1 only.
5. Submission: exactly 15,000 rows, columns `id,label`; every id from sample_submission `usecols=['id']`; all labels in the allowed 18 spellings; no NaNs; no placeholder labels copied from sample_submission; model used for submission trained on train only.
6. Metrics plausibility: OOF macro-F1 and per-class/confusion consistent with the saved artifacts; no suspiciously perfect scores suggesting leakage; baseline is reasonable.
7. Determinism: two runs byte-identical for OOF/test predictions and submission (same seed); FE1 text nits fixed (24.5->24.0, §4 note, 134 assertion).
8. Data integrity: md5s match A1; no data file modified. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status empty; state whether submission is tracked.
9. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
