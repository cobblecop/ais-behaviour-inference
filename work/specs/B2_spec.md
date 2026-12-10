Task B2 — Solve the label / registry-type puzzle (original Workstream B)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Read work/docs/DARKFLEET_PLAN_v2.md and work/docs/MANDATORY_SPEC_BLOCK.md first.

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

TASK — diagnostic EDA only (this is the ONE task allowed to read train_labels.csv)

You MAY read train_labels.csv for DIAGNOSTIC EDA ON TRAINING SHIPS ONLY. You must NOT:
- compute any label statistic on unlabelled or test ships (they have no labels);
- use label-derived aggregates as features, priors, thresholds, pseudo-labels or model inputs;
- use labels to hand-label any test ship;
- train a model;
- use sample_submission label values, leaderboard feedback, external AIS data or the Kaggle token.
Every label-based table you produce is DIAGNOSTIC ONLY and must be marked as such in the report.

BACKGROUND (verified in earlier EDA): registry vessel_type disagrees sharply with labels —
cargo_transit = 2,598 tanker + 1,668 cargo; tanker_transit = 1,932 cargo + 1,382 tanker;
trawling = 1,827 research + 1,496 fishing; research_survey = 710 fishing + 323 research.
Fishing vessels labelled trawling are 98.9% licensed; research vessels labelled trawling are 0.3%.

WHAT TO DO
1. For the four contested classes (cargo_transit, tanker_transit, trawling, research_survey),
   build per-ship DIAGNOSTIC statistics from train pings only: sog mean/std and speed-state
   shares; draught mean/std and mid-track change; dim_bow+dim_stern vs registry length_m;
   straightness and windowed straightness; turn-angle histogram; survey-line regularity /
   reversal count; receiver and rssi summary; firmware / ais_class / msg_type / destination
   diversity; night/day differences; weather and current alignment.
2. Join registry (vessels.csv), licences.csv (as-of E1), port_calls.csv (as-of E1),
   registry_history.csv (strict UTC E1) and sectors.csv. For fishing/neighbour cells also
   compute licence gear (longline / purse_seine / trawl, mapped explicitly to longlining /
   purse_seining / trawling), licence presence, and as-of validity.
3. Cross-tabulate every diagnostic statistic by (label, registry vessel_type). Determine
   whether the physical evidence (size/draught/kinematics/gear) aligns more with the LABEL or
   with the REGISTRY TYPE, and quantify: e.g. mutual information / separation ratio, bimodality
   within each label, and which cells look like misdeclared registry types vs noisy labels.
4. Specifically test the hypothesis that the research-vs-fishing split inside trawling /
   research_survey is driven by licence presence rather than true vessel role, and that the
   cargo-vs-tanker split inside the transit labels is driven by hull size/draught rather than
   behaviour. Report evidence for or against each.
5. Produce a clear conclusion with recommended downstream treatment: which of the two fields
   to trust, what weak features to keep, and what not to infer for test ships.

DELIVERABLES (all inside the repo)
- work/scripts/b2_label_type_puzzle.py — reproducible, label-use-disclosed diagnostic script.
- work/reports/b2_*_output.txt — raw tables/values.
- work/reports/B2_report.md — findings, conclusion, E1-E10 audit log, and explicit statement that
  all label-derived numbers are diagnostic-only and never used as features or test-set labels.

FOLDED-IN BOOKKEEPING (three lines from the B1-FIX review — do these too)
- work/INDEX.md: add rows for work/specs/B1_FIX_spec.md, work/specs/B1_FIX_REVIEW_spec.md and
  work/reports/B1_FIX_report.md.
- work/reports/B1_FIX_report.md: replace ephemeral `/tmp/b1_committed.txt` / `/tmp/b1_rerun.txt`
  references with the durable command
  `diff -q <(uv run work/scripts/b1_ping_quality.py) work/reports/b1_ping_quality_output.txt`.
- work/reports/B1_report.md: split the msg_type=3 median-dt line into unlabelled 1759 s and test
  1765 s (currently "1605 s (AS) / 1759 s (BB)").
- Commit everything; wake files are gitignored so `git status --short` must stay clean.

STRICT CONSTRAINTS
- Do NOT modify, move, rename or delete any *.parquet/*.csv; MD5s must match the A1 baseline.
- Do NOT write production features, train a model, or create a submission.
- No external data, no leaderboard, no Kaggle token. Keep all artifacts under work/.

FINISH (exactly once, after work is done):
orca orchestration send --from term_7f41c0ed-c576-4fd8-b5ad-eaa51acb650b --type worker_done --subject "B2 label/registry-type puzzle complete" --body "<3 sentences: what you did, what you found, what is left>" --task-id <TASK_ID> --dispatch-id <DISPATCH_ID> --outcome succeeded --report-path "work/reports/B2_report.md" --environment local
Use --outcome failed only if you could not finish.
