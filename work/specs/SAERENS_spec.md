Task SAERENS — BB class-prior correction from unlabelled data (parallel-safe)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only for source priors.

PARALLEL SAFETY
- Another task (FTCT) may update outputs/submission.csv and section5_* files. Do NOT touch them.
- Write only SAERENS files and a CANDIDATE outputs/submission_saerens.csv. Never overwrite
  outputs/submission.csv or section5_*; no shared writes.

INPUTS
- Base OOF/test probabilities: work/reports/ensemble_add_weighted_oof_probs.parquet (25,000x22)
  and ensemble_add_weighted_test_probs.parquet (15,000x20).
- Unlabelled BB probabilities: look for an existing 25,000x18 unlabelled probability artifact
  (e.g. pseudo/teacher outputs). If none exists, generate them label-free from the same adopted
  full-train ensemble-add/CatBoost recipe on the 25k unlabelled FE1 features (no labels), save as
  work/reports/saerens_unlabelled_probs.parquet (gitignored), and document it.
- Source priors: TRAIN label distribution (train-only). Test/unlabelled labels never used.

METHOD
1. Estimate target (BB unlabelled) class priors with Saerens–Latinne–Decaestecker EM:
   iterate p_t(y|x) ∝ p_s(y|x) * (pi_t(y)/pi_s(y)); update pi_t = mean p_t; fixed iterations/
   convergence; SEED-free/deterministic.
2. Apply the corrected posteriors to the TEST probabilities, then the existing Section 5 rule
   (median per-class multipliers + rescue alpha, read from section5_multipliers.csv / report) —
   or document the exact rule used. Write outputs/submission_saerens.csv (15,000 ids, exact 18
   labels, no NaN/dups).
3. Validate the correction:
   - report estimated BB priors vs AS priors and the KL/JS shift;
   - simulate prior shift on AS OOF (e.g. reweight to the estimated BB prior or a uniform prior)
     and confirm the EM recovers the simulated priors; report class-distribution changes;
   - do NOT claim BB accuracy (no BB labels); this is a prior-shift adjustment, not a supervised
     gain.
4. Recommend adopt/not: adopt only if the estimated priors are plausible (no collapse of rare
   classes) and the simulated-prior recovery works; otherwise leave the current submission. Do
   not tune on the public leaderboard.

DELIVERABLES
- work/scripts/saerens_prior.py, estimated-prior and simulated-recovery metrics, candidate
  submission, work/reports/SAERENS_report.md (method, priors, shift, simulation, candidate
  distribution, recommendation, E1-E10, W-SAER-1), INDEX rows.
- Two-run deterministic; commit code/report/small metrics (candidate submission optionally);
  no data modification; no test labels/sample_submission labels; no shared-file overwrite.

FINISH (exactly once): worker_done with estimated priors, simulated recovery, candidate
distribution, and recommendation.
