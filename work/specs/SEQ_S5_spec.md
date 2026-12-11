Task SEQ-S5 — add the sequence model to the Section 5 base and re-tune end-to-end

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only.

INPUTS
- Sequence probs: work/kaggle/seq-out/seq_oof_probs.parquet (25,000x22),
  seq_test_probs.parquet (15,000x20).
- Base: work/reports/ensemble_add_weighted_{oof,test}_probs.parquet (argmax 0.3791).
- Section 5 tuner: work/scripts/section5_tune.py + section5_multipliers.csv (0.3844 rule),
  rescue OVR scores, C1 primary folds.

TASK
1. Combine sequence with the ensemble-add base by a nested per-fold weight w (and, if time, a
   per-class weight w_c with shrinkage): fit w/w_c on folds != k only, evaluate on fold k.
2. Re-run the FULL Section 5 tuning on the sequence-augmented OOF: per-class multipliers
   (same grid/shrinkage) + rescue alpha, fitted on folds != k, evaluated on fold k; median test
   rule. This is the end-to-end test that the previous merge skipped.
3. Compare nested OOF: Section5 0.3844 vs sequence-augmented Section5; paired bootstrap 1,000
   seed 20261210; per-class deltas (especially rescue_assist, drifting_breakdown, longlining).
   Also report the per-class selective blend if a class's sequence gain is CI-supported.
4. If the sequence-augmented Section5 is better with a CI excluding 0, write CANDIDATE
   outputs/submission_seq_s5.csv using the median test rule; validate 15k ids/18 labels/no
   NaN/dups. Do NOT overwrite outputs/submission.csv. If not, no candidate.
5. Two-run deterministic; commit code/report/metrics; no data modification; no test/unlabelled
   labels; sequence probs are model predictions, not labels.

FINISH (exactly once): worker_done with the sequence-augmented Section5 nested result, delta/CI,
per-class table, and candidate decision.
