MANDATORY SPEC BLOCK — paste verbatim into EVERY downstream Dark Fleet worker spec.
Authoritative plan: work/docs/DARKFLEET_PLAN_v2.md. Read it before starting.

PROJECT SEED POLICY (binding): the ONE project seed is SEED=20261210. Use it for every split, model, resampling and bootstrap (numpy, sklearn, LightGBM, XGBoost, CatBoost, torch, KMeans). Never use 42 or any other seed anywhere in this project.

NON-NEGOTIABLE ENFORCEMENT (violations stop the task and require a redo):
E1. As-of temporal joins: no post-ping/post-track side-table value may be used. port_calls
    filtered to departure < track_start (prefer arrival < track_start) and never overlapping
    the track; licences require valid_from <= ping_date <= valid_to plus sector+gear match at
    each ping; registry_history date < date(track_start) in UTC (strict; 84/21/24 excluded),
    i.e. CAST(date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)
    (pandas, Series-safe: pd.to_datetime(ts, unit='s', utc=True).dt.normalize());
    destination as-of each ping, never backfilled.
E2. Nested cross-fitting: outer StratifiedGroupKFold (groups = encounter pairs/components,
    capped size, stratified by label); inner K-1 folds fit EVERY label-derived artifact
    (cleaner, noise matrix, weights, OOF meta-features, AS z-scores, thresholds/multipliers,
    priors). A row's own fold never contributes to what predicts that row; final model
    cross-fitted again after cleaning. No public-leaderboard tuning.
    E2 owner guard (BINDING DEFAULT): the capped primary folds (work/reports/c1_folds_primary.csv) plus owner-feature masking via work/reports/c1_owner_fold_guard.csv are the default CV. Ships in the guard file (182 multi-fold owners, 15,605 / 25,000 = 62.4% of train ships) MUST NOT use owner-derived features by default (owner fleet size, owner mean registry changes, owner type entropy, shell-owner flags, any owner-fleet aggregate). The forced-owner variant (work/reports/c1_folds_primary_forcedowner.csv) is COMPARISON-ONLY and CURRENTLY UNSAFE (one 22,125-ship component; min class-per-fold 1; identity_swap and rescue_assist below 8 in some folds). Any alternative fold variant must be demonstrated SAFE before use; merely comparing it does NOT authorise modelling on it.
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
    already-committed diagnostic SOLELY for a byte-identical reproducibility check is permitted
    if disclosed in the report (see W4); it is NOT a precedent for ad-hoc label reads, and any
    new label analysis still requires a fresh explicit authorisation. No new label-derived
    artifact (feature, prior, threshold, pseudo-label, model input) may result from such a re-run.

Data facts: train 25k AS / unlabelled 25k BB / test 15k BB, pairwise-disjoint ship IDs;
pings 4,538,039 / 3,171,783 / 1,898,423; ts is Unix seconds; 18 labels with identity_swap=78,
rescue_assist=97; registry vessel_type is corrupted by design (use as weak feature only).

CV ANSWER: prefer StratifiedGroupKFold over plain GroupKFold (macro-F1 with 78/97-sample
classes; plain grouping leaves unstable rare-class fold counts). Audit per-fold class counts;
if a class has <8 per fold, use 3 folds or repeated stratified group CV; add leave-one-region-out
and a temporal holdout (last 3 weeks AS) plus adversarial validation.
