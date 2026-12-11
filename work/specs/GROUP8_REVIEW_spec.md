Fresh-eyes diff review of GROUP8 — read-only, strict label-free audit

Reviewer: DeepSeek V4.1 Flash 1017. Do NOT modify ANY file, do NOT train, do NOT handle the token.

Review target: git DIFF after baseline c7f4b97 (`git log --oneline c7f4b97..HEAD`, `git diff c7f4b97..HEAD`). Read work/specs/GROUP8_spec.md, work/reports/GROUP8_report.md, work/scripts/fe_group8.py, work/features/fe_group8_manifest.csv, feature schema, any notebooks under notebooks/, work/INDEX.md, git status.

STRICT AUDIT:
1. LABEL-FREE: no train_labels.csv read/statistic anywhere; no challenge labels used as targets/features/priors/thresholds; no sample_submission label values; no leaderboard; no external AIS; no token. Any violation is a BLOCKER. (Predicting vessels.csv vessel_type is registry metadata, allowed; verify it is the only supervised target.)
2. Trajectory sequences: built from pings only, sentinels masked, duplicates aggregated, deterministic order/padding; all 65,000 ships covered (train + unlabelled + test).
3. Embeddings/reconstruction: trained self-supervised without labels; per-ship embeddings + recon error for all 65k; transductive label-free caveat documented; no label-derived features.
4. Registry-type auxiliary model: target is vessels.csv vessel_type only; P(type) + discrepancy features documented as auxiliary/noisy; no challenge labels; no test hand-labelling.
5. Shift audit: KS/PSI + seeded adversarial AUC for the learned block; manifest KEEP/RELATIVISE/DROP; pure region proxies flagged; embeddings region caveat documented.
6. Kaggle/GPU compliance if used: dataset/notebook PRIVATE; only provided data; no AIS-pretrained weights; token never printed/copied/committed/logged; notebook committed and reproducible; fallback documented otherwise.
7. Determinism: fixed seeds/deterministic torch/data order; two-run byte-identical (CPU) or documented deterministic GPU run; md5s intact; no data file modified.
8. Diff hygiene: one clean commit (or expected commits), no credentials/.venv/raw data staged, wake files ignored, git status empty. Anything else wrong or out of place?

DELIVERABLE
BLOCKER / WARNING / NOTE findings with exact references and fixes, then verdict (safe / conditional / unsafe). A review finding problems is still outcome=succeeded.

FINISH (exactly once): use the worker_done command and terminal handle given in the dispatch/wake message for this review.
