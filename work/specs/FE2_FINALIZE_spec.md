Task FE2-FINALIZE — commit the FE2-FIX changes and write the report

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210. LABEL-FREE (no train_labels).

The previous FE2-FIX turn made uncommitted edits and stopped before committing. Current observed state:
- work/features/fe2_manifest.csv now has 21 DROP; enc_stitch_gain_* / enc_draught_delta_* DROP; enc_time_5km_h DROP (missingness proxy); enc_time_1km_h KEEP.
- work/scripts/baseline_model.py dead `__i` removed.
- .gitignore now has exceptions for the four baseline metric CSVs (they are untracked files ready to add).
- work/reports/FE2_FIX_report.md is missing; the stray `-l` exists.

DO:
1. Verify the FE2-FIX changes are internally consistent: re-run `work/scripts/fe2_encounter.py` twice and confirm byte-identical manifest/artifacts; confirm no DROP feature is emitted as a model input, no label reads, NaN gate applied, BASE metric CSVs exist and the baseline still runs/asserts.
2. Write work/reports/FE2_FIX_report.md with before/after (DROP 13 -> 21; enc_stitch_gain_*/enc_draught_delta_* near-degenerate; enc_time_5km_h missingness proxy; 1-km family re-audit; BASE tracking now true; dead code removed; stray -l removed), the two-run hashes, and an E1-E10/label-free audit.
3. Remove the stray `-l`. Update work/INDEX.md for FE2-FIX rows.
4. Commit only FE2-FIX/BASE paths: work/scripts/fe2_encounter.py, work/features/fe2_*, work/reports/FE2_*, work/reports/fe2_*, work/scripts/baseline_model.py, work/reports/BASELINE_report.md, work/reports/baseline_*.csv, .gitignore, work/INDEX.md, work/specs/FE2_FIX*.md. Do NOT stage work/kaggle/*, GROUP8 files, or other workers' specs/artifacts.
5. `git status --short` must be clean except intentionally untracked/other-worker files; report it.
6. Finish with exactly one worker_done.

CONSTRAINTS: no labels; no train_labels.csv; no data file modification; no model/submission changes beyond the existing baseline code.
