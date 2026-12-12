Task SELF-TRAIN — calibrated self-training on unlabelled + test (transductive, bounded)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only.

GOAL
Test whether calibrated pseudo-labels on the 25k unlabelled + 15k test BB tracks improve AS OOD
performance when added to training. This is transductive (test features are used unlabelled);
it does NOT use test labels or hand-labelling. Document the rule interpretation.

STRICT PROTOCOL (no AS validation leakage)
- Outer = C1 primary StratifiedGroupKFold folds.
- For each outer fold k: train the teacher on folds != k only; predict the 25k unlabelled and
  15k test ships (per-fold teacher, not the global full-train model); calibrate probabilities on
  the teacher's OOF/inner predictions; select pseudo-labels with class-balanced quotas/confidence
  thresholds; train the student on folds != k + pseudo-labelled unlabelled/test; evaluate on
  fold k ORIGINAL labels.
- Never use fold k labels in the teacher, calibration, or pseudo-label selection. Test/unlabelled
  have no labels; pseudo-labels are model predictions.
- Do not hand-label test. Do not use leaderboard feedback. No external data.

CALIBRATION / SELECTION
- Calibrate teacher probabilities (temperature scaling and/or per-class isotonic) on OOF; report
  ECE/NLL before/after.
- Pseudo-label selection: per-class calibrated confidence thresholds, class-balanced quotas,
  cap total pseudo weight (e.g. <=50% of labeled mass), protect rare classes (identity_swap/
  rescue_assist only at very high confidence), exclude low-confidence rows.
- Compare hard vs soft pseudo-labels; student weights on real rows = cleaned soft_conflict,
  pseudo rows weighted by confidence (capped).

EVALUATION
- AS OOD primary/region/temporal macro-F1 vs base 0.3791 and live Section5 0.3844; per-class,
  paired bootstrap 1,000 seed 20261210.
- Report target-domain diagnostics (pseudo coverage/class distribution/confidence, teacher-student
  agreement, test prediction shift). Do NOT claim BB accuracy (no labels).
- Adopt only if AS OOD improves with a CI excluding 0 (or a clear targeted gain without broad
  degradation). If adopted, write CANDIDATE outputs/submission_selftrain.csv only (never overwrite
  outputs/submission.csv); validate 15k ids/18 labels/no NaN/dups.

DELIVERABLES
- work/scripts/self_train.py, metrics, work/reports/SELF_TRAIN_report.md (protocol, calibration,
  selection, A/B table, per-class, bootstrap, target diagnostics, E1-E10, W-ST-1), INDEX rows.
  Two-run deterministic where feasible; commit code/report/small metrics; no data modification;
  no test labels/sample_submission labels.

FINISH (exactly once): worker_done with AS OOD before/after, pseudo coverage, and candidate decision.
