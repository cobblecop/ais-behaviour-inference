Fresh-eyes diff review of FE1 — read-only, strict label/leakage audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline 2a420c9 (`git log --oneline 2a420c9..HEAD`, `git diff 2a420c9..HEAD`). Read work/specs/FE1_spec.md, work/reports/FE1_report.md, work/scripts/fe1_featurize.py, work/features/fe1_feature_manifest.csv, the feature outputs' schema (read metadata/headers only as needed), work/INDEX.md, git status.

STRICT AUDIT (answer each explicitly):
1. LABEL-FREE: grep the whole diff for train_labels.csv, label statistics, sample_submission label values, leaderboard, external data or token. Any label read or label-derived feature is a BLOCKER (FE1 needed none).
2. C2 manifest gating: verify no DROP feature appears as a model input; RELATIVISE features are emitted only through the fold-aware transform (no raw versions in production); KEEP features as-is.
3. E1 as-of compliance: port_calls departure < track_start and no overlap; licences valid_from <= ping_date <= valid_to with sector+gear; registry_history date < date(track_start) in UTC; destination as-of per ping, never backfilled. Flag any post-track use.
4. E2 owner guard: for ships in c1_owner_fold_guard.csv, owner-derived features must be NaN/masked with an availability flag; verify the guard is actually joined and applied.
5. E6/E7: sentinels masked before kinematics; duplicates aggregated and rates dedup-based; no sentinel value used as a number.
6. Feature groups 1–5 and 7: confirm the delivered inventory covers the spec (track hygiene, kinematics/behaviour signatures, stated-vs-observed, MPA/sector/licence/ports as-of, registry/owner with guard, weather/sea-relative fold-aware). Confirm Group 6 and Group 8 are NOT implemented here (out of scope).
7. Fold-aware Group 7 contract: AS z-scores fitted per training fold only; BB stats from the label-free unlabelled+test pool; no full-train global normalisation; document the contract for modelling.
8. Data integrity and determinism: md5s match the A1 baseline; no *.parquet/*.csv data modified; two-run byte-identical feature outputs/checks; schema/NaN/inf handling explicit; no label columns; large feature outputs gitignored appropriately. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty.
9. Anything else wrong or out of place that would contaminate modelling or violate the contract.

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review (Orca reassigns handles).
