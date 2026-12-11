Task PAIRWISE — identity_swap stitch, rescue_assist tow, and edge classifier (Group 6)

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

TASK — targeted pairwise detectors using label-free Group 6 features. Labels are TRAIN-only
targets/evaluation (W-PAIR-1). Partner labels are NEVER features.

A. Edge dataset (label-free features):
   - Use work/features/fe2_encounter.parquet (61 per-ship features) and the label-free episode
     table work/reports/fe2_episodes.parquet (102,278 episodes) / fe2_encounter.py detector.
   - Build candidate pair edges over train AS and BB (unlabelled+test), including test↔unlabelled.
   - Per edge: min/median distance, duration, relative speed, COG alignment, shared-slow time,
     draught delta, partner vessel_type one-hots, pre/post gap, encounter at night, distance to
     shore/depth, and the identity-swap stitch diagnostics (d(A_before,B_after)+
     d(B_before,A_after) vs self-continuation; reciprocal dim/firmware/ais_class changes).
   - Do NOT use any challenge label as a feature. Use C1 encounter/owner groups so both endpoints
     of a pair stay in the same fold; never split a pair across train/validation.

B. identity_swap stitch detector:
   - Positive edges from TRAIN ships sharing identity_swap (both IDs labelled); negatives from
     other encounters. Train a binary classifier (LightGBM, SEED=20261210, class-balanced) on
     edge features with group-aware OOF; report precision/recall/AP at top-k and per-fold.
   - Note the FE2 finding that only 8/25,000 ships change dims and 0 change firmware/ais_class,
     so the reciprocal-geometry family may have little signal; be honest about performance.
   - Output per-ship identity_swap score (max over edges) for train/unlabelled/test.

C. rescue_assist tow detector:
   - Positive edges from TRAIN ships sharing rescue_assist; features emphasizing one ship
     drifting / nav_status=2 / low sog before the encounter, partner approach, matched motion and
     COG toward port afterward, tug partner. Train/evaluate as in B with group-aware OOF.
   - Output per-ship rescue_assist score for train/unlabelled/test.

D. Pairwise edge classifier (four classes):
   - One edge model for fuel_transfer, catch_transshipment, rescue_assist, identity_swap using
     the edge dataset; multi-label or one-vs-rest; class-balanced; group-aware OOF.
   - Report per-class precision/recall/AP and per-ship top-score distributions. Enforce
     reciprocity from predicted probabilities only (A and B scores consistent); never from labels.
   - Output per-ship scores for the four classes for train/unlabelled/test (max/sum over edges).

E. Honest evaluation and decision:
   - For each detector, report OOF precision/recall/AP and coverage at high-confidence thresholds,
     plus label-noise caveat (train labels are noisy). Do not claim gains unsupported by OOF.
   - State whether each detector is strong enough to add to Section 5 as features or as a
     post-processing signal, and how to combine (binary detector scores vs edge model scores).

F. Fold in the two G6 review doc corrections: G6_ABLATION_report §10.1 test↔unlabelled episode
   count 17,407 -> 34,733 (total 102,278; train↔BB=0); FE2 degeneracy text `!=0` vs code `>0`
   (change the code to !=0 or correct the text; decisions unchanged at 7/8).

G. Deliverables: work/scripts/pairwise_detectors.py (or a small package), edge dataset parquet,
   per-ship score tables under work/features/ (label-free), OOF metrics CSVs, and
   work/reports/PAIRWISE_report.md (dataset sizes, class counts, per-class AP/PR, per-ship score
   summaries, reciprocity checks, E1-E10 audit, W-PAIR-1, honest conclusion). Add INDEX rows.
   Two-run deterministic for edge scores; commit code/report/small artifacts; do not commit large
   raw edge parquet if >50 MB (keep under work/features/cache, gitignored, document).

STRICT CONSTRAINTS
- Labels TRAIN-only for supervised training/evaluation; no label-derived features; partner labels
  never features; no test hand-labelling; no sample_submission/leaderboard/external/token.
- No data file modification; MD5s must match A1. Do not use Group 8 or any DROP feature.
- No submission change required in this task; produce detector scores for Section 5.

FINISH (exactly once, after work is done):
orca orchestration send --from <handle-from-dispatch-brief> --type worker_done --subject "PAIRWISE detectors complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/PAIRWISE_report.md" --environment local
Use the task/dispatch IDs and handle from the dispatch brief.
