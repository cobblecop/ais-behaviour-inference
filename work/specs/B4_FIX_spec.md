Task B4-FIX — label-safe episode table, dedup, and claim corrections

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
E10. Record an E1-E10 audit in your report; any deviation needs a written waiver. Re-running an
    already-committed diagnostic solely for a byte-identical reproducibility check is permitted
    if disclosed (see E10 W4); it is not a precedent for ad-hoc label reads, and any new label
    analysis still needs fresh explicit authorization and must create no new label-derived artifact.
=======================================================================================

TASK — keep label use TRAIN-only and diagnostic; make the reusable pair source label-free.

1. Label-safe episode output (review W2): make `b4_episodes_full.csv` LABEL-FREE — drop
   `a_label`, `b_label`, `a_pair_lab`, `b_pair_lab`, `pair_class` and any other label-derived
   column. Write label tags only to a separately named `b4_episodes_diagnostic.csv` (clearly
   marked DIAGNOSTIC ONLY). Add a header line / README/INDEX note: A3/A4 MUST NOT import the
   label-tagged diagnostic file; only the label-free episode table is a reusable pair source.
2. Central waiver (review W1): add W-B4-1 to work/audit/E10_waivers.md recording the TRAIN-only
   diagnostic pairwise label use, that labels identify known pairs only, that no label-derived
   threshold/prior/pair flag is a feature/model/test path, and that production thresholds must be
   refit per fold under E2 with reciprocity only from predicted probabilities (E3). Remove the
   duplicate waiver text from the report or cross-reference the central entry.
3. Candidate/ping dedup (review W3): dedupe candidate pings to `(ship_id, ts)` (or one
   representative per `(ship_id, bucket)` using a deterministic rule) BEFORE the pair join;
   compute `n_ping_pairs`, `shared_slow_s` and all episode percentiles per unique pair-bucket.
   Correct the E7 claim in the report and regenerate all episode outputs.
4. Min-duration wording (review W4): the code's `dur=(hi-lo)*600+600` yields 600 s for a single
   bucket. Either state the rule as ">=1 bucket (600 s = 10 min)" and keep it, or require
   `hi > lo` if >=2 buckets is intended. Make code and report agree; note duration p10=600.
5. Draught-delta claim (review W5): the output's `a_draught_delta_p50`/`b_draught_delta_p50`
   are 0.0 m, not 1.0 m. Either compute and report the actual partner mean-draught difference
   with a named column, or remove the 1.0 m claim and report 0.0 m consistently.
6. E6 wording (review N1): sentinels are NOT used in detection (candidate SQL filters only
   sog<=10 and nav2_frac uses nav_status==2); state that accurately instead of "excluded".
7. Identity upper bound (review N2): label the 35.9% stitch-gain as an upper bound (nearest-ship
   at post-jump time without the reciprocal dim/firmware check), or add the reciprocal check and
   report the stricter number.
8. Rescue-recall caveat (review N3): note that `PAIR_SOG_FILTER=10 kn` may exclude fast rescue/tow
   geometries and is a plausible cause of the low rescue recall (5/181).
9. Determinism: sort by `(ship_id_a, ship_id_b, t_start)` before writing, and make two
   consecutive runs byte-identical for the regenerated outputs.
10. work/INDEX.md: add B4_FIX spec/report rows when done. Commit; wake files stay gitignored;
    `git status --short` must be empty.

STRICT CONSTRAINTS
- Label use remains TRAIN-only and diagnostic; no label statistic on unlabelled/test ships; no
  label-derived feature/model/threshold/test path; no test hand-labeling; no submission.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No external data, leaderboard or Kaggle token. Keep artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B4-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B4_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
