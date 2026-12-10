Task B1-FIX — correct B1 report inaccuracies before B2

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative block: work/docs/MANDATORY_SPEC_BLOCK.md (strict UTC rule).

==================== MANDATORY SPEC BLOCK (verbatim, authoritative) ====================
NON-NEGOTIABLE ENFORCEMENT (violations stop the task and require a redo):
E1. As-of temporal joins: no post-ping/post-track side-table value may be used. port_calls
    filtered to departure < track_start (prefer arrival < track_start) and never overlapping
    the track; licences require valid_from <= ping_date <= valid_to plus sector+gear match at
    each ping; registry_history date < date(track_start) in UTC (strict; 84/21/24 excluded,
    2/0/0 same-day + 82/21/24 later-day); destination as-of each ping, never backfilled.
E2. Nested cross-fitting: outer StratifiedGroupKFold (groups = encounter pairs/components,
    capped size, stratified by label); inner K-1 folds fit EVERY label-derived artifact
    (cleaner, noise matrix, weights, OOF meta-features, AS z-scores, thresholds/multipliers,
    priors). A row's own fold never contributes to what predicts that row; final model
    cross-fitted again after cleaning. No public-leaderboard tuning.
E3. Pair-label discipline: partner pings/registry only, NEVER partner labels; pair labels are
    targets only; reciprocity from predicted probabilities only; encounter pairs stay in one
    fold; log the grouping used and cap giant components (fall back to pair-level grouping).
E4. Reproducibility: git init in THIS workspace, .gitignore raw data, commit code + uv.lock +
    private Kaggle notebook + plan; remove stray `-l`; pin env in this workspace.
E5. Kaggle: dataset and notebook PRIVATE, only provided data uploaded, no external AIS data,
    no AIS-pretrained weights (generic pretrained libs OK), notebook in the write-up, token
    never in chat/repo/logs/specs.
E6. Mask sentinels heading=511, rot=-128, nav_status=15 before kinematics.
E7. Aggregate (ship_id, ts) duplicates ~0.99%; do not let them inflate coverage/ping-rate.
E8. Uniform/balanced weights + per-class thresholds; no empirical-prior weighting; no
    label smoothing that flattens rare classes; binary detectors for rare classes.
E9. Never use sample_submission labels (all cargo_transit placeholders) or leaderboard
    feedback as signal. Final file: exactly 15,000 rows, columns id,label, exact 18 spellings.
E10. Record an E1-E10 audit in your report; any deviation needs a written waiver.
=======================================================================================

WHAT TO FIX (documentation + one code comment only; no new analysis code, no features)

Source of truth: work/reports/b1_ping_quality_output.txt (committed, byte-identical to a re-run
of `uv run work/scripts/b1_ping_quality.py`). Do NOT change that output or the script's results.

1. work/reports/B1_report.md line ~35 (jitter TEST row) — regenerate from the committed output:
   TEST jitter n=27,293 / median=0.0523 / MAD=0.0285 / p95=0.2125 / p99=1.1596
   (currently wrongly 27,631 / 0.0509 / 0.0278 / 0.211 / 1.217).
2. work/reports/B1_report.md line ~71 (dt TEST row) — regenerate from the committed output:
   TEST dt n=830 / p90=2,566 / p99=7,122 / max=181,469 / >1h share=4.93%
   (currently wrongly 826 / 2,559 / 7,096 / 187,056 / 4.90%).
3. Qualify the "S is ~2x noisier than T" conclusion in B1_report: keep the median observation
   (train T 0.0442 vs S 0.0931 km) but add that T has a much heavier tail in train
   (T p95 0.7588 vs S 0.2562; T p99 1.7554 vs S 1.1573), and that unlabelled/test T p95 is
   lower than S — so the effect is split- and quantile-dependent. Change the advice to
   "receiver- AND tail-aware normalisation" rather than a blanket 2x correction.
4. Correct two factual ranges in B1_report: anchorage share 0.04-0.11% (test R02 = 0.11%,
   not 0.08% max); msg_type=3 BB >1h share 21.49-21.67% (test 21.49%, unlabelled 21.67%).
5. work/scripts/b1_ping_quality.py — add a short comment near the differing-payload check noting
   it inspects 8 columns, but the full-row exact-duplicate counts equal the key-duplicate
   counts (44,931 / 31,404 / 18,796), so the exact-duplicate conclusion does not depend on
   those 8 columns. Do not change any computed value.
6. README.md — add `uv run work/scripts/b1_ping_quality.py` next to the existing run commands.
7. Commit these edits; wake files remain gitignored; verify `git status --short` is empty.

STRICT CONSTRAINTS
- Do NOT open train_labels.csv; no label statistics or label-derived features; no sample_submission
  label values, leaderboard, external data, or Kaggle token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- Do NOT change b1_ping_quality output values, write production features, train a model, or make
  a submission. B1 aggregates remain diagnostic-only.

DELIVERABLE
Write work/reports/B1_FIX_report.md with before/after values, the corrected conclusion wording,
and final git status. Finish with exactly one worker_done (IDs inserted at dispatch).
