Task GROUP8-FIX — address GROUP8 review warnings (W1, W2, W4 + notes; skip W3)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. Seed policy: SEED=20261210. LABEL-FREE (no train_labels).

Context: GROUP8 ran on Kaggle (private kernel noelsams/dark-fleet-group8, COMPLETE); outputs are in
work/kaggle/out (65,000x38 block, 35 features) and summarized in work/reports/GROUP8_RESULTS.md.
Review verdict CONDITIONAL; do NOT rerun Kaggle and do NOT provide W3 two-run evidence (skip W3).

DO (local docs/contracts/artifacts only):
1. W1 — deliverable path/tracking. Copy the verified block to work/features/fe_group8.parquet
   (add a .gitignore exception or state the tracked path), and commit work/scripts/fe_group8.py or
   designate work/kaggle/group8_kernel.py as the exact training script in the spec/INDEX. Ensure
   downstream Section 5 can find the block. Do not commit the 14 MB parquet twice.
2. W2 — block safety. Treat the learned block as region-carrying, not a clean inductive KEEP set:
   - add work/scripts/group8_transform.py with a label-free `relativise_group8()` that per-sea/
     per-fold rank/quantile-transforms ALL embeddings (and recon errors), fitted on training-fold
     AS ships and the label-free BB pool; no global full-train fit;
   - update the manifest/contract so embeddings are RELATIVISE_ALL (not KEEP-as-is), ptype/
     type_discrepancy are AUXILIARY (clipped/ranked), and `split`/`domain` are never model inputs;
   - add a block-level adversarial/region check on the transformed block (seeded, label-free) and
     report residual AUC; if still high, document the required OOD/grouped validation.
   - update GROUP8_RESULTS/report/INDEX with the W2 contract; state KEEP 23 is not safe alone.
3. W4 — misleading text. Fix the "near-pure region proxies are DROPped in production" sentence in
   work/reports/GROUP8_report.md and work/kaggle/group8_kernel.py to "none crossed the DROP gate in
   this run"; regenerate/replace the local report. Do not re-push the kernel.
4. Notes: keep raw AUC sign alongside auc_alone; clip/rank-transform type_discrepancy and call it
   diagnostic; correct the dead unregistered-refit flag text; correct the ptype_fishing rule
   explanation; add work/kaggle/out/ to .gitignore (or clean it) and remove the stray -l;
   document enable_internet/least privilege; make work/scripts/fe_group8.py tracked or point to the
   committed kernel.
5. Commit only GROUP8 paths: work/features/fe_group8*, work/scripts/group8_transform.py,
   work/scripts/fe_group8.py (if tracked), work/reports/GROUP8_*, work/kaggle/group8_kernel.py
   (text fix only), .gitignore, work/INDEX.md, work/specs/GROUP8_FIX*.md. Do NOT stage FE2 files,
   KAGGLE-REMOTE data, credentials, or other workers' artifacts. If INDEX is concurrently edited,
   stage only if no conflict; otherwise commit it separately.
6. Finish with exactly one worker_done.

CONSTRAINTS: no labels; no Kaggle rerun; no token handling; no data file modification; do not touch
the running FE2 finalize files.
