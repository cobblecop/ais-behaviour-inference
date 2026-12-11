Task SEQ — supervised AIS sequence model on Kaggle GPU

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Use Kaggle GPU via the token at
~/.kaggle/access_token (never print/copy/log/commit it). Private datasets/kernel only.

GOAL
Train a supervised per-track sequence classifier (1D-CNN + BiGRU + attention) on the AIS step
sequences, C1 OOF, and save OOF/test probabilities for an ensemble-add evaluation. This is
model diversity on a different representation, not another tabular feature.

DATA PACKAGING (private Kaggle)
- Reuse the existing private dataset `noelsams/dark-fleet-group8-data` (pings + vessels + port
  calls + ports + registry/sectors/zones; no labels).
- Create a SECOND private dataset `noelsams/dark-fleet-seq-labels` containing ONLY:
  train_labels.csv, work/reports/c1_folds_primary.csv, work/reports/conflearn_cleaned_labels.csv
  (+ dataset-metadata.json with title/id). No external data; upload only these derived training
  artifacts (private).
- Kernel dataset_sources = both datasets. Kernel is private, GPU enabled, internet false if torch
  is preinstalled (else true for pip), no public assets.

KERNEL (script kernel, private)
1. Build per-step sequences for all 65,000 ships from pings: dt, step distance, dsog, d_cog,
   heading-cog diff (mask 511), sog-current, receiver code, rssi norm, dist_shore norm, depth
   norm, nav_status; dedup (ship_id,ts), deterministic sort/truncation/pad (L=64 or 128), mask.
   No labels in inputs.
2. Model: Conv1d -> BiGRU -> attention pooling -> MLP -> 18 classes; dropout; class-balanced /
   focal loss with CONFLEARN soft_conflict sample weights (train rows only); 5 C1 outer folds,
   fixed epochs/early stop on an INNER validation split (never the outer fold); no test labels.
3. Evaluate C1 OOF macro-F1/top-1/per-class/per-fold; paired bootstrap vs the 0.3791/0.3844
   base later (save probs). Also save test probabilities from the full-train fit.
4. Save to /kaggle/working: seq_oof_probs.parquet (25,000x22), seq_test_probs.parquet
   (15,000x20), seq_metrics.csv, seq_per_class.csv, seq_fold_metrics.csv, SEQ_report.md, config.
5. Determinism: fixed seeds, torch deterministic/cudnn deterministic; document any GPU
   nondeterminism. Two-run not required remotely, but seed/flags must be fixed.
6. Push the kernel and poll until QUEUED/RUNNING; report the kernel slug/URL and output download
   command. Do not wait for full completion; local merge is a follow-up task.

LOCAL FOLLOW-UP (not in this task)
- Download outputs, evaluate ensemble-add (nested weights) against 0.3791/0.3844, and only merge
  into the submission if CI-supported. Do not overwrite outputs/submission.csv here.

DELIVERABLES
- work/scripts/seq_model_kernel.py (training script), work/kaggle/seq/ kernel-metadata.json,
  dataset staging for the labels dataset, work/reports/SEQ_report.md (architecture, fold metrics,
  caveats, kernel URL/status), INDEX rows. Commit code/report/spec; no large data/credentials.
- No labels/test labels in features; no test hand-labelling; no external AIS; token never exposed.

FINISH (exactly once): worker_done with the kernel URL/slug/status and the download command.
