Fresh-eyes diff review of PSEUDO — read-only, strict pseudo-label/OOF audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: the PSEUDO commit(s) after CONFLEARN (`git log --oneline ec5e550..HEAD`, `git diff ec5e550..HEAD`). Read work/specs/PSEUDO_spec.md, work/reports/PSEUDO_report.md, work/scripts/pseudo_label.py, pseudo-label table/schema, OOF/test probabilities, metrics, work/INDEX.md, git status.

STRICT AUDIT:
1. Labels TRAIN-only; pseudo-labels only on the 25k unlabelled BB; NO test pseudo-labelling; no test labels; no sample_submission/leaderboard/external/token; no data modification.
2. Nested teacher protocol: for each outer C1 fold, teacher trained only on other folds, pseudo-labels unlabelled, student trained on training folds + pseudo-BB, evaluated on held-out AS fold against original labels; no AS validation leakage into teacher; final teacher/student documented.
3. Pseudo-label selection: pre-registered per-class thresholds/quotas, rare-class protection, total pseudo weight cap, hard vs soft comparison; no pseudo-labels dominate; uncertain low-confidence rows excluded.
4. Evaluation: AS OOD primary/region/temporal macro-F1, per-class, paired bootstrap 1,000 seed 20261210; honest BB caveat (no labels, only proxy/diagnostics); recommendation follows evidence.
5. Leakage: pseudo-labels are predictions, not labels; no label-derived features; no test pseudo-labelling; no clean-subset selection.
6. Determinism: two-run byte-identical pseudo tables/metrics; hashes; large artifacts gitignored.
7. Diff hygiene: one clean commit, no credentials/.venv/raw data, wake files ignored, git status clean. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
