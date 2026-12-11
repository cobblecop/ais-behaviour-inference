Task SMOTE — fold-internal oversampling experiment

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only.

HARD RULE
Resampling is fit and applied ONLY on the training rows of each outer C1 fold. Never resample
before the split, never touch the validation fold, never synthesize validation/test ships, and
never resample the test set. Document this in code and report.

CV REQUIREMENT
The outer CV MUST be the C1 primary folds, which are StratifiedGroupKFold grouped by
encounter/owner components; do NOT substitute a random split or plain StratifiedKFold for the
outer evaluation. If an inner split is needed for sampler hyperparameters, use
StratifiedGroupKFold with the same groups (or StratifiedKFold only if the group structure is
provably absent, documented). Never let a group/pair span train and validation.

DATA / BASE
- FE1 features: 53 KEEP + 55 REL via fold-relativise on the C1 primary folds. No Group8/DROP.
- Cleaned weights available (conflearn soft_conflict) but SMOTE+weights interaction is tricky:
  test both (a) class-balanced real-sample baseline without soft weights, and (b) soft_weight on
  real samples + synthetic weight 1.0, documented.
- Reference: base ensemble-add 0.3791 / Section5 0.3844.

VARIANTS (pick the best per imblearn; time-boxed)
- none (baseline LightGBM, class-balanced)
- SMOTE
- BorderlineSMOTE
- ADASYN
- SVMSMOTE if fast enough
Use categorical handling for integer codes (SMOTENC or one-hot) and a conservative sampling
strategy (e.g. cap rare classes at 20-30% of majority, not full 1:1) to avoid synthetic
overfitting; protect identity_swap/rescue_assist from aggressive synthesis.

EVALUATION
- Outer C1 folds; for each fold k: fit the sampler on trf only (optionally inner split for
  sampler hyperparams), train the same LightGBM recipe on the resampled training set, evaluate
  on the untouched validation fold k against original labels.
- Nested OOF macro-F1/top-1/per-class/per-fold; paired bootstrap 1,000 seed 20261210 vs base
  0.3791 and Section5 0.3844. Report synthetic counts/class ratios per fold.
- Adopt only if nested macro-F1 improves with a CI excluding 0 (or a clear class-level gain
  without broad degradation). If adopted, write candidate outputs/submission_smote.csv only
  (never overwrite outputs/submission.csv); validate 15k ids/18 labels/no NaN/dups.

DELIVERABLES
- work/scripts/smote_experiment.py, metrics CSVs, work/reports/SMOTE_report.md (fold-internal
  proof, variant table, per-class, bootstrap, synthetic ratios, recommendation, E1-E10,
  W-SMOTE-1), INDEX rows. Install imbalanced-learn locally via uv if absent. Two-run
  deterministic; commit code/report/small metrics; no data modification; no test/unlabelled
  labels; no sample_submission labels.

FINISH (exactly once): worker_done with the variant table and adoption decision.
