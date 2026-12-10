Task FE2 — Feature Engineering Group 6: multi-ship encounter graph

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.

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

TASK — LABEL-FREE Group 6 encounter features for train, unlabelled and test.

Do NOT open train_labels.csv. Partner labels are NEVER features. No diagnostic label-tagged
episode file import. No sample_submission labels, leaderboard, external data or token.

1. Encounter graph: build over BOTH seas:
   - train AS: 25,000 ships;
   - BB: 40,000 ships = `unlabelled_pings.parquet` + `test_pings.parquet` (critical: a test
     ship may meet an unlabelled ship).
   Reuse the B4 label-free detector logic (time-bucket + spatial grid/KDTree, dedup E7, sentinel
   mask E6): episodes at 5 / 1 / 0.5 / 0.2 km with a minimum duration (>=1 bucket = 10 min).
   Reconstruct per pair: min/median distance, duration, relative speed, COG alignment,
   shared-slow time, draught before/after and delta, partner vessel_type from registry,
   pre/post AIS gap, and the identity_swap cross-track stitch score + reciprocal
   dim_bow/dim_stern/firmware/ais_class change diagnostics.
2. Per-ship features (aggregate over partners, label-free):
   - counts: distinct partners within 5/1/0.5/0.2 km; number of episodes; total encounter time;
   - strongest partner: min distance, max duration, partner vessel_type one-hots,
     partner-type compatibility flags (tanker/bunker, fishing+reefer, tug+broken-down);
   - kinematics: relative speed, COG alignment, shared-slow fraction, draught delta sign/magnitude;
   - context: dist_shore/depth at encounter, pre/post gap, encounter at night;
   - identity-swap: max stitch gain, reciprocal transponder-geometry change count.
   Add symmetry/reciprocity consistency checks (A and B must see the same episode).
3. Shift audit for the NEW feature block (label-free): per-feature KS/PSI and a small seeded
   adversarial AS-vs-BB AUC (SEED=20261210, StratifiedKFold) to flag features that are pure
   region proxies. Mark such features DROP/RELATIVISE in a Group 6 manifest; do not let raw
   region proxies into production.
4. Compatibility: features must align to ship_id for all 65,000 ships (missing = NaN, no
   imputation); provide a manifest (feature, family, decision KEEP/RELATIVISE/DROP, notes) and
   a fold-safety note: encounter features are transductive but label-free; C1 groups keep
   encounter pairs in the same behavioural fold; no labels used.
5. Deliverables: work/scripts/fe2_encounter.py, work/features/fe2_encounter.parquet (or split
   files), work/features/fe2_manifest.csv, raw outputs under work/reports/, and
   work/reports/FE2_report.md with episode counts per sea, feature inventory, symmetry checks,
   shift audit, E1-E10 audit, and label-free statement. Add FE2 rows to work/INDEX.md.
6. Fold in the BASE review fixes: correct BASELINE_report §2 DROP wording (present only as raw
   diagnostics, never selected) and §1's 108 = 53 KEEP (includes 2 categoricals) + 55 RELATIVISE;
   state artefact tracking in §7/INDEX (OOF/test/metrics regenerable; submission tracked); add
   the hard DROP set-intersection assertion in baseline_model.py and remove dead `__i`/`feats`.
7. Determinism: two consecutive runs byte-identical. Commit; wake files gitignored;
   `git status --short` empty.

STRICT CONSTRAINTS
- NO labels of any kind; no label-derived features; no partner-label use; no test hand-labelling.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match A1.
- No model training on behaviour labels and no submission in FE2; the adversarial shift audit is
  diagnostic only.
- Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_fec0f353-65f0-41b6-8938-67f053555cd6 --type worker_done --subject "FE2 encounter features complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/FE2_report.md" --environment local
Use --outcome failed only if you could not finish.
