Task C2-FIX — reconcile manifest/report and correct unsupported claims

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0. LABEL-FREE task.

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

WHAT TO FIX (label-free; no train_labels.csv)

1. Reconcile manifest vs report (review W1/W2):
   - `has_imo` is a binary point mass (single-feature rank AUC 0.7715) and cannot be fixed by
     "per-sea quantile buckets". Move it to DROP (with reason: binary point mass, still carries
     ~0.77 sea AUC; no valid relativisation) and remove its RELATIVISE entry/counterpart.
   - `draught_mean` is vessel size: move it from KEEP to RELATIVISE (per-sea z/quantile),
     consistent with B3's size-relativisation guidance; update its reason.
   - Regenerate `c2_feature_manifest.csv` so it matches these decisions, update the
     DROP/RELATIVISE/KEEP counts (recompute from the manifest, not from the old 14/25/12), and
     make C2_report §6 lists/counts exactly match the manifest.
2. Unsupported numbers (review W3): C2_report §1/§4(b) claims "best 2-feature depth-3 tree
   0.8537 (wind_anomaly_z + gap_gt1h_share)" and "linear model 0.567". These are not in
   `c2_adversarial_output.txt`. Either regenerate the exact probe with the same exclusions and
   save the raw output, or delete/replace the claims with the committed output values (the saved
   pair probe shows `has_imo` pairs at 1.0000). No unsupported number may remain.
3. Point-mass wording (review W4): replace "single-feature AUCs are all ≈0.50 after ranking"
   with an accurate statement: continuous features are ≈0.50 after per-sea ranking, while
   point-mass/binary rows remain separable (list the actual output values: has_imo 0.7715,
   n_port_calls_asof 0.3939, frac_in_mpa 0.1561, sog_slow_share 0.7879) and need buckets or DROP.
4. Clarify the matrix shape (review N1): the cached matrix is 65,000 rows x 55 columns = 51
   candidate features + ship_id/split/domain/track_start_utc; state this explicitly.
5. INDEX: add C2_FIX spec/report rows; keep all C2 artifacts.
6. Determinism: if any output is regenerated, two consecutive runs byte-identical.
7. Commit; wake files stay gitignored; `git status --short` must be empty.

STRICT CONSTRAINTS
- LABEL-FREE: do NOT open train_labels.csv; no label statistics; no sample_submission label
  values; no leaderboard; no external data; no Kaggle token.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match the A1 baseline.
- No behaviour model, no submission. Adversarial diagnostics stay diagnostic-only.
- Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "C2-FIX complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/C2_FIX_report.md" --environment local
Use --outcome failed only if you could not finish.
