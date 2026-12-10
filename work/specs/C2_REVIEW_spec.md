Fresh-eyes diff review of C2 — read-only, strict label-free audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT write code/submissions, do NOT handle the token.

Review target: git DIFF after baseline 589df12 (`git log --oneline 589df12..HEAD`, `git diff 589df12..HEAD`). Read work/specs/C2_spec.md, work/reports/C2_report.md, work/scripts/c2_adversarial_validation.py, work/reports/c2_* outputs + c2_feature_manifest.csv, work/INDEX.md, work/specs/C1_FINAL2_REVIEW_spec.md, work/reports/C1_FINAL2_report.md, git status.

STRICT AUDIT (answer each explicitly):
1. LABEL-FREE: grep the whole diff for train_labels.csv, label statistics, sample_submission label values, leaderboard, external AIS or token. Any label read or label-derived artifact is a BLOCKER (C2 needed none).
2. Feature matrix obeys E1 as-of rules (port_calls departure < track_start, etc.), E6 sentinel masking and E7 duplicate aggregation; no raw post-track side-table value used.
3. Adversarial validation: seeded deterministic LightGBM (random_state=20261210, deterministic=True, force_row_wise=True), StratifiedKFold(5, shuffle, 20261210) with mean ± spread, plus the owner-grouped GroupKFold sensitivity check. Re-run twice in /tmp/opencode scratch and confirm byte-identical.
4. Is c2_feature_manifest.csv present with one row per feature and DROP/RELATIVISE/KEEP + reason? Does it actually DROP raw lat/lon, raw port/sector/zone IDs, raw weather, and month/day? Are the sea-relative replacements listed?
5. Residual AUC on the pruned+relativised set: is it materially lower, and is the reconciliation with B3's 0.9996 ± 0.0001 accurate (differences vs contradictions)?
6. Does any DIAGNOSTIC adversarial output accidentally become a feature/model/prediction/test path? It must stay diagnostic only.
7. Are the two C1-FINAL2 folded notes fixed: hard-coded old handle removed from C1_FINAL2_REVIEW_spec; stray-`l` wording corrected in C1_FINAL2_report?
8. Data integrity: md5s match A1 baseline; no *.parquet/*.csv modified. Diff hygiene: one clean commit, no credentials/.venv/raw data staged, wake files ignored, `git status --short` empty. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact file/commit references and concrete fixes, then verdict (safe / conditional / unsafe) and top 3 changes. A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review (Orca reassigns handles; do not hard-code an old handle).
