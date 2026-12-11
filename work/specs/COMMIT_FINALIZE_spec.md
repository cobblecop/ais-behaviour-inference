Task COMMIT-FINALIZE — make two clean scoped commits (FE2-FIX, GROUP8-FIX)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2

The working tree contains completed but uncommitted work from two tasks. Do NOT change code or
rerun anything; only verify and commit the intended paths, and write a short report.

CURRENT STATE
- FE2-FIX/BASE changes are largely STAGED already: .gitignore, work/INDEX.md, fe2_encounter.parquet,
  fe2_manifest.csv, fe2_output.txt, fe2_shift.csv, fe2_symmetry.csv, BASELINE_report.md,
  baseline_model.py, fe2_encounter.py, FE2_FIX_report.md, baseline_*.csv, FE2 specs.
- GROUP8-FIX changes are mostly UNTRACKED/unstaged: work/features/fe_group8.parquet (14 MB),
  fe_group8_contract.csv, work/scripts/group8_transform.py, work/scripts/fe_group8.py,
  work/reports/GROUP8_RESULTS.md, GROUP8_report.md, GROUP8_W2_transform.md,
  work/kaggle/group8_kernel.py (text fix), GROUP8 specs, INDEX GROUP8 rows.
- work/kaggle/out/ is large private Kaggle output; keep it ignorable/untracked.
- No stray `-l` should remain.

DO
1. Verify no credentials/token/large raw data are staged (`git diff --cached --name-only`; no
   kaggle.json/access_token, no work/kaggle/data, no data/*.parquet). If any, unstage.
2. Commit 1 — FE2-FIX/BASE: stage exactly the FE2/BASE paths above (including FE2_FIX_report.md
   and the four baseline metric CSVs) and commit with message
   "FE2-FIX: degeneracy + NaN-rate gate + BASE tracking".
3. Commit 2 — GROUP8-FIX: stage exactly the GROUP8 paths above (including the 14 MB feature block;
   add a .gitignore exception if needed), plus the unstaged INDEX GROUP8 rows, and commit with
   message "GROUP8-FIX: W1/W2/W4 review fixes (relativise-all contract, report text)".
   Do not include FE2 files in this commit.
4. Add `work/kaggle/out/` to .gitignore if not already covered (or leave it untracked); add
   `work/logs/fe2_finalize/` only if small and text, otherwise ignore it. Do not commit Kaggle
   dataset data or credentials.
5. Write work/reports/COMMIT_FINALIZE_report.md with the two commit hashes, files per commit, and
   the final `git status --short`. Commit that report (or include it in commit 2 if cleaner).
6. Finish with exactly one worker_done.

CONSTRAINTS: no labels; no Kaggle rerun; no token; no data file changes; do not modify FE2/GROUP8
code beyond gitignore/report needs.
