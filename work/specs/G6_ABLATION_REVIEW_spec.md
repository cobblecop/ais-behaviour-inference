Fresh-eyes diff review of G6-ABLATION — read-only

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: the G6-ABLATION commit(s) after c20e2db (`git log --oneline c20e2db..HEAD`, `git diff c20e2db..HEAD`). Read work/specs/G6_ABLATION_spec.md, work/reports/G6_ABLATION_report.md, work/scripts/g6_ablation.py, saved A/B/C OOF predictions/metrics, work/INDEX.md, git status.

STRICT AUDIT:
1. Labels TRAIN-only for targets/evaluation; no label-derived features; no test hand-labelling; no sample_submission/leaderboard/external/token; no data modification.
2. Fold/hyperparameter discipline: A/B/C use the SAME C1 primary folds and the SAME LGBM-A hyperparameters; no random split; no Group8; no DROP features.
3. Group6 gating: B uses exactly the 33 KEEP; C adds the 7 RELATIVISE via a label-free per-sea/fold transform (AS training-fold stats, BB label-free pool; no global full-train fit); DROP never used; NaN not imputed.
4. Metrics: A reference reproduces ~0.3294; OOF macro-F1/top-1/per-class/per-fold and paired bootstrap (1,000, seed 20261210) are computed correctly on out-of-fold predictions; the recommendation follows the stated decision rule honestly.
5. Leakage: feature matrices do not include labels, partner labels, split/domain as model inputs, or diagnostic label files; OOF predictions are strictly out-of-sample.
6. The two FE2 doc corrections are present (AS–BB wording; 4 vs 7/8 positive-only nz).
7. Determinism/reproducibility: two-run byte-identical for A and augmented OOF predictions; hashes recorded.
8. Diff hygiene: one clean commit (or expected), no credentials/.venv/raw data, wake files ignored, git status clean. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
