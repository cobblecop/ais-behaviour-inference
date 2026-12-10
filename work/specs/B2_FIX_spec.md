Task B2-FIX — correct B2 diagnostic claims and bookkeeping

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Authoritative block: work/docs/MANDATORY_SPEC_BLOCK.md.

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

WHAT TO FIX (documentation + script cleanup; do NOT change any computed result)

1. E1 audit correction (review W1):
   - work/scripts/b2_label_type_puzzle.py docstring (~line 17) and work/reports/B2_report.md §8
     claim a sectors.csv join ("sector via ship centroid") that does NOT exist in the code.
     REMOVE the claim (do not implement a new join in B2).
   - B2_report §7 says "All E1 as-of rules enforced" — false. The `licences_asof` calculation
     uses the TRACK MIDPOINT, not per-ping `valid_from <= ping_date <= valid_to`. Relabel it
     explicitly as a "mid-track diagnostic approximation" and add a sentence that B3 MUST use
     the per-ping E1 rule with sector AND gear matching. Keep registry_history and port_calls
     claims as-is (they are correct).
2. Summary overclaim (review W2): replace "while the label itself does not separate them"
   (summary and §3) with wording consistent with MI=0.5660 nats: within a label, size/speed
   separate registry type (Cohen d up to 2.69 LOA) while shape/behaviour metrics do not (d<0.15);
   label and type are moderately associated (MI 0.566 nats) but not bijective. Do not claim
   zero association.
3. work/INDEX.md: add a row for work/specs/B2_REVIEW_spec.md.
4. Script dead code / naming (review notes): remove the unused `net = np.hypot(0, 0)  # placeholder`
   and the unused `cols_no_label` plus its "save the diagnostic frame" comment (nothing is saved).
   Rename `loa_mismatch_km` to `loa_mismatch_m` (values are metres). Keep printed output unchanged
   apart from a label rename that does not alter numbers.
5. B2_report wording: change "byte-copies" of registry length to "near-copies (<=0.30 m)"; add a
   one-line note that `sep_ratio` reports |Cohen d| so "+" signs denote magnitude, not direction.
6. Re-run `uv run work/scripts/b2_label_type_puzzle.py` and confirm output is byte-identical to
   work/reports/b2_label_type_puzzle_output.txt (use `diff -q`). No computed value changes.
7. Commit; wake files stay gitignored; verify `git status --short` empty.

STRICT CONSTRAINTS
- You MAY NOT need labels for these edits; do NOT open train_labels.csv again. No label statistics,
  no label-derived features, no test hand-labeling, no model, no submission.
- Do NOT modify any *.parquet/*.csv; MD5s must match A1 baseline. No external data, leaderboard or
  Kaggle token. Keep artifacts under work/.

DELIVERABLE
Write work/reports/B2_FIX_report.md with before/after text for each fix, the diff -q verification,
and final git status. Finish with exactly one worker_done (IDs inserted at dispatch).
