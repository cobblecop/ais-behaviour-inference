Task C1-FINAL2 — last documentation corrections

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative seed policy: SEED=20261210 everywhere, never 42/0.

TASK (documentation only; no labels, no analysis, no data changes)

1. work/INDEX.md — add the row for work/specs/C1_FINAL_REVIEW_spec.md (all other C1/C1-FIX/
   C1-FINAL artifacts are already listed).
2. work/docs/MANDATORY_SPEC_BLOCK.md — clarify the E2 owner-guard line so it cannot be misread
   as authorising the unsafe forced-owner variant. Required meaning:
   - The capped primary folds (`work/reports/c1_folds_primary.csv`) plus owner-feature masking
     via `work/reports/c1_owner_fold_guard.csv` are the BINDING DEFAULT.
   - Ships in the guard file (182 multi-fold owners, 15,605/25,000 = 62.4%) must not use
     owner-derived features by default.
   - The forced-owner variant (`c1_folds_primary_forcedowner.csv`) is COMPARISON-ONLY and
     CURRENTLY UNSAFE (one 22,125-ship component; min class-per-fold 1; identity_swap and
     rescue_assist below 8 in some folds). Any alternative fold variant must be demonstrated
     safe before use, and merely comparing it does not authorise modelling on it.
   Keep the plan/C1 report wording consistent with this.
3. Optional hygiene (review N1): add a code-level comment in starter_notebook.ipynb next to the
   `random_state=0` cell saying it is provided challenge boilerplate, not project pipeline code,
   and its seed is not reusable; the project seed is 20261210. Do not otherwise change behavior
   and keep the notebook valid JSON.
4. Commit; wake files stay gitignored; verify `git status --short` is empty.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv or any label file; no label statistics, no model, no submission.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No external data, leaderboard or Kaggle token.

DELIVERABLE
Write work/reports/C1_FINAL2_report.md with the edits and final git status. Finish with exactly
one worker_done (IDs inserted at dispatch).
