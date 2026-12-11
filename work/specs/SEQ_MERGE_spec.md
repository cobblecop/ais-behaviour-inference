Task SEQ-MERGE — fetch the Kaggle sequence model and test the ensemble add

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Kaggle token at ~/.kaggle/access_token (never
print/copy/log/commit it). Private assets only.

1. Poll the private kernel `noelsams/dark-fleet-seq` status until COMPLETE or ERROR (timeout ~75
   min). If ERROR, report the log tail and stop. If still running at timeout, report the status.
2. On COMPLETE, download outputs:
   `uv run kaggle kernels output noelsams/dark-fleet-seq -p work/kaggle/seq-out`
   Verify seq_oof_probs.parquet (25,000x22), seq_test_probs.parquet (15,000x20), metrics.
3. Evaluate the sequence model as a new ensemble member:
   - C1 OOF macro-F1/top-1/per-class; compare to base 0.3791 and Section5 0.3844.
   - Ensemble-add with a nested weight (fold k weight fit on folds != k only) against the
     ensemble_add_weighted base; paired bootstrap 1,000 seed 20261210.
   - If adopted in principle, apply the existing Section5 median multipliers + rescue alpha to
     the combined probabilities and write a CANDIDATE outputs/submission_seq.csv only (do NOT
     overwrite outputs/submission.csv). Validate 15k ids/18 labels/no NaN/dups.
4. Report: sequence OOF table, ensemble-add delta/CI, per-class deltas, candidate distribution,
   adoption recommendation, E1-E10 audit, hashes. Two-run determinism where applicable.
   Commit code/report/small metrics; no data modification; no labels/test labels; sequence
   features are label-free and the model uses train labels only as targets.

CONSTRAINTS: private Kaggle only; no external AIS; no test hand-labelling; no leaderboard tuning.
Do not touch PSEUDO/FE2/G8/Section5 files except reading base probs.

FINISH (exactly once): worker_done with sequence OOF, ensemble delta/CI, and candidate decision.
