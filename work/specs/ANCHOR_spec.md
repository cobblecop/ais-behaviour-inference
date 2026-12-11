Task ANCHOR — targeted at_anchor / loiter / drift / fuel submodel

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210 everywhere. Labels TRAIN-only for training/eval.

PROBLEM
The dominant error sink is `at_anchor` (3,508 predictions; ~1,447 leak into rendezvous_wait,
drifting_breakdown, fuel_transfer). One targeted fix touches four classes.

BASE
- Nested ensemble-add probabilities: work/reports/ensemble_add_weighted_oof/test_probs.parquet
  (0.3791). Section 5 tuned submission exists at 0.3844; do NOT overwrite it — write a candidate
  outputs/submission_anchor.csv if your correction is adopted.
- Features: FE1 53 KEEP + 55 REL (fold_relativise), Group 6 KEEP 33 + REL 7 (per-fold, label-free;
  work/features/fe2_encounter.parquet + fe2_manifest), labels train-only. Use cleaned weights
  where appropriate; no Group8/DROP.

TASK
1. Candidate set: TRAIN ships where the base ensemble argmax is `at_anchor` (and optionally ships
   with at_anchor prob above a nested-selected threshold). Target 4 classes: at_anchor,
   rendezvous_wait, drifting_breakdown, fuel_transfer (optionally catch if it helps).
2. Train a specialist (LightGBM/CatBoost multiclass, class-balanced, fixed iterations/no outer
   early stop) on the candidate set with FE1 + Group6 + anchor/port/depth/current-alignment/
   kinematics features. C1 folds; fit per outer fold k on folds != k; evaluate on fold k.
3. Correction: replace/blend base probabilities for candidate ships with specialist probabilities
   (blend alpha / threshold tuned nested only). Compare nested OOF macro-F1, per-class F1/confusion
   vs base 0.3791 and the current 0.3844; paired bootstrap 1,000 seed 20261210.
4. Adopt only if nested OOF improves with a CI excluding 0 or the four target classes improve
   materially without broad degradation. If adopted, write outputs/submission_anchor.csv from the
   base test probs + correction; do NOT overwrite outputs/submission.csv (another task may
   update it). Report the exact integration rule.
5. Deliverables: work/scripts/anchor_submodel.py, metrics/confusion, work/reports/ANCHOR_report.md
   (candidate size, specialist table, correction table, bootstrap, integration rule, E1-E10,
   W-ANCHOR-1), INDEX rows. Two-run deterministic; commit code/report/small metrics; no data
   modification; no test labels; no label-derived features; Group6 features are label-free.

FINISH (exactly once): worker_done with specialist/corrected nested macro-F1, target-class deltas,
and whether the candidate submission was written.
