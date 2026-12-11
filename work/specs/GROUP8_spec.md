Task GROUP8 — Feature Engineering Group 8: learned representations (label-free)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210 everywhere, never 42/0.
GPU: use the Kaggle token ONLY if needed (see E5/GPU rules below); otherwise torch CPU is fine.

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

TASK — LABEL-FREE learned representation features. Do NOT open train_labels.csv. No challenge
labels anywhere. No sample_submission labels, leaderboard, external AIS, or Kaggle token in logs.

1. Build normalized trajectory step sequences for all 65,000 ships (train AS + unlabelled/test
   BB) from pings: dt, step distance, dsog, d_cog, heading-cog diff (sentinels masked, E6),
   sog - current along COG, receiver code, rssi normalized, dist_shore normalized, depth
   normalized, nav_status code. Deduplicate (E7), sort by ts, truncate/pad deterministically
   (document max length and padding mask). No labels.
2. Train a self-supervised masked-ping reconstruction model (1D-CNN and/or BiGRU autoencoder)
   on all 65k tracks at SEED=20261210. Extract per-ship bottleneck embeddings (low-dim, e.g.
   16-32) plus reconstruction-error summaries (mean/p95/max). Document the transductive-but-
   label-free training and the CV-optimism caveat (E2/E10).
3. Auxiliary registry-type model (LABEL-FREE): train a classifier to predict `vessels.csv`
   `vessel_type` from trajectory + draught + dims + port_calls as-of features (NOT challenge
   labels). Output per-ship P(type) over the 7 registry types and a discrepancy feature
   vs the recorded registry type (e.g. 1 - P(recorded)). State that registry type is noisy and
   this is auxiliary, not a replacement for the challenge label.
4. Shift audit for the learned block: per-feature KS/PSI and a seeded adversarial AS-vs-BB AUC
   (SEED=20261210); flag pure region proxies and mark KEEP/RELATIVISE/DROP in a Group 8 manifest.
   Embeddings are label-free but may still encode region; document and recommend per-sea use.
5. Deliverables: `work/scripts/fe_group8.py`, per-ship features
   `work/features/fe_group8.parquet` (ship_id + embeddings + recon errors + type probs +
   discrepancy), `work/features/fe_group8_manifest.csv`, raw metrics under `work/reports/`,
   `work/reports/GROUP8_report.md` (architecture, training, embeddings, shift audit, E1-E10,
   label-free statement, transductive caveat), and INDEX rows. If Kaggle GPU is used, commit the
   notebook under `notebooks/` and the exact training script; document the private dataset/notebook.
6. Determinism: torch deterministic algorithms, fixed seeds, fixed data order; two consecutive
   CPU smoke runs byte-identical for the feature output (or a documented deterministic GPU run).
   Commit; wake files gitignored; `git status --short` empty.

GPU / KAGGLE RULES (only if needed)
- Use credentials already configured (`~/.kaggle/kaggle.json` or KAGGLE_* env). Never print, copy,
  log or commit the token.
- Keep the dataset and notebook PRIVATE; upload only the provided data; no public dataset/kernel.
- No AIS-pretrained weights; generic pretrained architectures are fine.
- If GPU is unavailable or Kaggle fails, fall back to a smaller CPU model and document it.

STRICT CONSTRAINTS
- NO challenge labels; no train_labels.csv; no test hand-labelling; no submission.
- Do NOT modify any *.parquet/*.csv data file; MD5s must match A1.
- Adversarial/shift diagnostics stay diagnostic only; no model on challenge labels.
- Keep artifacts under work/ (plus the private notebook under notebooks/).

FINISH (exactly once, after work is done):
orca orchestration send --type worker_done --subject "GROUP8 learned representations complete" --body "<3 sentences: what you did, what you found, what is left>" --outcome succeeded --report-path "work/reports/GROUP8_report.md" --environment local
(Use the task/dispatch IDs and --from handle from your dispatch brief.)
