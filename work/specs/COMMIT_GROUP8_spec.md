Task COMMIT-GROUP8 — commit the pending GROUP8-FIX paths only

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Do not change code or rerun anything; only stage/commit the GROUP8 paths and write a short report.

Pending (current `git status`):
- M .gitignore (work/kaggle/out ignore)
- M work/INDEX.md (GROUP8 rows; FE2 rows may already be committed)
- M work/kaggle/group8_kernel.py (W4 text)
- M work/reports/GROUP8_RESULTS.md
- M work/reports/GROUP8_report.md
- ?? work/features/fe_group8.parquet (14MB), work/features/fe_group8_contract.csv
- ?? work/reports/GROUP8_W2_transform.md, work/reports/group8_smoke_output.txt
- ?? work/scripts/fe_group8.py, work/scripts/group8_transform.py
- ?? work/specs/GROUP8_*.md, KAGGLE_PUSH_spec.md, COMMIT_GROUP8_spec.md
- ?? stray `-l` (remove)

DO:
1. Remove the stray `-l`.
2. Add `work/kaggle/out/` to .gitignore if not already covered.
3. Stage exactly the GROUP8 paths above plus the GROUP8 INDEX rows, the .gitignore change, the
   COMMIT-GROUP8 spec/report. Do NOT stage FE2 files, work/kaggle/data, credentials, or other
   workers' artifacts.
4. Commit with message: "GROUP8-FIX: W1/W2/W4 review fixes (relativise-all contract, report text)".
5. Write work/reports/COMMIT_GROUP8_report.md with the commit hash, file list, and final
   `git status --short`; include it in the commit if clean.
6. Do not push anything to Kaggle; no labels; no token.
7. Finish with exactly one worker_done.
