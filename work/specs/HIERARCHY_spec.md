Task HIERARCHY — grouped specialists for anchor/stationary and fishing confusion

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only for training/evaluation.

BASE
- Nested ensemble-add probs: work/reports/ensemble_add_weighted_oof/test_probs.parquet (0.3791).
- Live Section 5 reference: 0.3844; sequence rescue-only 0.3879.
- FE1 features (53 KEEP + 55 REL via fold_relativise), Group6 KEEP/REL label-free per-fold,
  licences/sectors/ports/port_calls as-of, cleaned soft_conflict weights.
- C1 primary StratifiedGroupKFold folds only (no random/plain split). Group6/DROP excluded.

TASK
1. Candidate sets from BASE argmax (predictions, not labels):
   - STATIONARY: base argmax in {at_anchor, rendezvous_wait, drifting_breakdown, fuel_transfer}.
   - FISHING: base argmax in {trawling, longlining, purse_seining, research_survey, mpa_fishing,
     unlicensed_fishing}.
2. Train two grouped specialists (multiclass LightGBM/CatBoost, class-balanced × soft weights,
   fixed iterations, no outer early stopping):
   - Stationary specialist on STATIONARY ships with FE1 + Group6 + distance-to-port/anchorage,
     depth, current alignment, kinematics/nav_status.
   - Fishing specialist on FISHING ships with FE1 + Group6 + licence/sector/date/gear match,
     survey-line/loop/set-soak-haul kinematics, depth/current.
   Each fitted on folds != k, evaluated on fold k; hyperparams/blend alphas tuned nested only.
3. Correction: for candidate ships, blend base probabilities with specialist probabilities
   (per-class alpha/switch tuned on folds != k); non-candidates keep base probs. Compare nested
   OOF macro-F1 vs 0.3791 and 0.3844, per-class/confusion, paired bootstrap 1,000 seed 20261210.
4. Adopt only if nested OOF beats 0.3844 with a CI excluding 0 (or the target groups improve
   materially without broad degradation). If adopted, write CANDIDATE
   outputs/submission_hier.csv only (never overwrite outputs/submission.csv); validate 15k ids/
   18 labels/no NaN/dups.
5. Report: candidate sizes, specialist tables, correction table, confusion deltas, bootstrap,
   integration rule, E1-E10, W-HIER-1. Commit code/report/small metrics; no data modification;
   no test/unlabelled labels; partner labels never features.

FINISH (exactly once): worker_done with grouped specialist/corrected nested macro-F1, target
class deltas, and candidate decision.
