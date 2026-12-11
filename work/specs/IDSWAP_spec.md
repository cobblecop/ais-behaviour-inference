Task IDSWAP — identity_swap track-discontinuity detector (no proximity requirement)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Labels TRAIN-only for training/evaluation.

CONTEXT
identity_swap is the rarest class (78 train ships) and the current ensemble F1 is ~0.049
(CatBoost ~0.115). Proximity/edge OVR failed (AP 0.023 vs 0.0615) and FE2 found only 8/25,000
ships change dims and 0 change firmware/ais_class. The remaining hypothesis: swaps manifest as
TRACK DISCONTINUITIES / ID alternation, not close encounters. Build a global detector.

DATA
- Pings for all 65k ships (train/unlabelled/test); FE1/Group6 features optional but label-free.
- Train labels only for supervised targets/eval. No partner labels as features; no test labels;
  no sample_submission labels; no external data.

METHOD
1. Per-ship discontinuity scan (label-free): consecutive pings -> implied speed, position jump,
   heading/COG break, draught/dim/firmware/ais_class change; flag candidate times. Compute
   max jump, jump count, teleport distance, reciprocal continuation error.
2. Global stitch matching (not proximity-limited): for each discontinuity of ship A at time t,
   search other ships B near the before/after positions at t-Δ/t+Δ (KDTree/geohash over all
   ships in that sea) and compute
   stitch_gain = self_continuation_error - cross_continuation_error(A_before->B_after,
   B_before->A_after). Also check ID alternation: two tracks whose nearest-neighbor positions
   swap at a common time. Use label-free trajectory/registry only.
3. Per-ship features: max/mean stitch gain, number of candidate partners, discontinuity counts,
   reciprocal geometry/firmware/ais_class changes, track interleaving score, FE1/Group6 context.
   Train a binary detector (LightGBM/CatBoost, class-balanced, fixed iterations/no outer early
   stop) on TRAIN labels with C1 group-aware folds; OOF AP/precision/recall/top-k. Use cleaned
   soft weights for training rows if appropriate; protect the 78 positives.
4. Evaluate honestly: AP vs the ensemble's identity_swap probability baseline; recall at
   thresholds; per-fold; paired bootstrap on AP (1,000, seed 20261210). If no signal, say so.
5. If signal is CI-supported, produce per-ship identity_swap scores for all 65k and an optional
   candidate submission boost (write outputs/submission_idswap.csv; do NOT overwrite
   outputs/submission.csv). Otherwise do not change the submission.
6. Deliverables: work/scripts/identity_swap_detector.py, score artifact (label-free), metrics,
   work/reports/IDSWAP_report.md (method, candidate counts, AP/PR, bootstrap, failure modes,
   E1-E10, W-IDSWAP-1), INDEX rows. Two-run deterministic; commit code/report/small metrics;
   no data modification.

STRICT
- identity_swap is a ship-level target; partner labels NEVER features; reciprocity from predictions.
- No test/unlabelled labels; no hand-labelling; no leaderboard; no sample_submission labels.
- Group8/DROP never used.

FINISH (exactly once): worker_done with OOF AP/PR vs ensemble baseline, signal verdict, and
whether a candidate was written.
