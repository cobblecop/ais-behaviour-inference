Task GROUP8-FETCH — download and summarize the completed Kaggle GROUP8 run

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2

The private Kaggle kernel noelsams/dark-fleet-group8 has status COMPLETE. Use the token at
~/.kaggle/access_token WITHOUT printing it:
  export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
  .venv/bin/kaggle kernels output noelsams/dark-fleet-group8 -p work/kaggle/out

DO:
1. Download the kernel output to work/kaggle/out (gitignored). List the files and inspect:
   fe_group8.parquet (shape/dtypes), fe_group8_manifest.csv, GROUP8_report.md, metrics CSVs.
2. Produce work/reports/GROUP8_RESULTS.md: a concise summary of the completed run — feature
   count/shape (embeddings + recon errors + registry-type probs + discrepancy), architecture/
   training, shift audit (KS/PSI + adversarial AUC), manifest KEEP/RELATIVISE/DROP counts and
   notable decisions, determinism evidence if present, and an explicit label-free statement
   (no train_labels.csv, no challenge labels; registry vessel_type is the only supervised target).
   Flag anything that looks wrong or out of place, and any feature that would leak region/sea.
3. Copy the small label-free deliverables that are useful for the repo (e.g.
   fe_group8_manifest.csv, GROUP8_report.md, metrics CSVs) into work/features/ and
   work/reports/ as appropriate. Do NOT commit the large parquet; keep it in work/kaggle/out.
4. Add GROUP8-FETCH rows to work/INDEX.md. Commit only the report/manifest/metrics/INDEX/spec
   paths; do NOT touch work/kaggle/data, credentials, FE2 files, or other workers' artifacts.
5. Finish with exactly one worker_done.

CONSTRAINTS: private Kaggle assets only; never print/copy/log/commit the token; no external AIS;
no labels beyond the registry vessel_type target; do not modify source data files.
