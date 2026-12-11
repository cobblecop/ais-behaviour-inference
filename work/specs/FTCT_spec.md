Task FTCT — integrate fuel_transfer/catch_transshipment edge scores + pairwise consistency

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210 everywhere. Labels TRAIN-only.

BASE
- Nested ensemble-add: work/reports/ensemble_add_weighted_oof_probs.parquet (25,000x22) and
  ensemble_add_weighted_test_probs.parquet (15,000x20), argmax 0.3791.
- Existing Section 5 tuner: work/scripts/section5_tune.py (nested multipliers + rescue alpha,
  0.3844). Extend it rather than reimplement.
- FT/CT edge scores: work/features/pairwise_ship_scores.parquet (fuel_transfer/catch_transshipment
  `{cls}_max`/`sum`; drop split/score_source/domain/n_edges; identity all-NaN; rescue handled).
  Pair-level scores/edges: work/features/pairwise_edges.parquet + pairwise outputs (use if a
  pair-level score column exists).
- Rescue OVR score remains the only adopted rare-class boost.

TASK
1. Late-fusion boost: add per-class alphas for fuel_transfer and catch_transshipment to the class
   logits/probabilities using their edge scores, jointly with the existing per-class multipliers
   and rescue alpha. Tune ONLY on folds != k for each outer C1 fold; evaluate on fold k; use
   log-space L2 shrinkage and the fixed grid; test rule uses the median across folds. No full-OOF
   or leaderboard tuning. Compare nested OOF: base 0.3791, current 0.3844, and FT/CT-boosted.
2. Pairwise consistency: for high-confidence FT/CT pairs (from the pair-level score table), enforce
   both endpoints get the class from predicted scores only (no labels). Evaluate whether
   consistency improves nested OOF (precision/recall and macro-F1). If pair-level scores are not
   available, implement consistency via both ships' FT/CT scores on edges and document the proxy.
3. Decide: adopt FT/CT boost/consistency only if nested OOF macro-F1 improves with a paired
   bootstrap CI excluding 0 (1,000, seed 20261210) or targeted FT/CT F1 improves materially.
   If adopted, regenerate outputs/submission.csv from the median test rule and back up the current
   submission as outputs/submission_pre_ftct.csv. If not, do not change the submission.
4. Report: FT/CT AP/score distributions, boosted nested table, per-class deltas, consistency
   effect, adopted alphas/medians, E1-E10 audit, hashes. Two-run deterministic; commit
   code/report/metrics/submission if changed. No data modification; no test labels; no
   sample_submission labels; edge scores are predictions.

FINISH (exactly once): worker_done with nested OOF before/after, FT/CT deltas, consistency result,
and whether the submission changed.
