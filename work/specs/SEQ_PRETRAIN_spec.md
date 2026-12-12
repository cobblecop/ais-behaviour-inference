Task SEQ-PRETRAIN — self-supervised pretraining on all 65k + supervised fine-tune (Kaggle GPU)

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Use repo-local .venv / `uv run`. SEED=20261210. Kaggle token at ~/.kaggle/access_token
(never print/copy/log/commit it). Private datasets/kernel only.

GOAL
A stronger supervised sequence model than the 0.3205 CNN/BiGRU: first self-supervised pretrain
the encoder on ALL 65,000 tracks (train + unlabelled + test, label-free), then fine-tune on the
25,000 labels with cleaned weights and C1 OOF. Save OOF/test probabilities for an ensemble-add.

DATA (private, existing)
- Pings: noelsams/dark-fleet-group8-data.
- Labels/folds/weights: noelsams/dark-fleet-seq-labels (train_labels.csv,
  c1_folds_primary.csv, conflearn_cleaned_labels.csv).
Create a NEW private script kernel noelsams/dark-fleet-seq-pretrain with both dataset sources.
GPU enabled, internet false if torch is preinstalled; no public assets.

MODEL / TRAINING
1. Per-step sequences (same 11 channels as Group 8): dt, step distance, dsog, d_cog,
   heading-cog diff (511 masked), sog-current, receiver, rssi norm, dist_shore norm, depth norm,
   nav_status; dedup, deterministic sort/pad (L=64 or 128), mask. Label-free.
2. Self-supervised pretraining on all 65k: masked-ping/-step reconstruction (mask random
   timesteps/channels) or a contrastive objective; encoder = TCN/Transformer or BiGRU; fixed
   seeds; document objective/epochs. No labels.
3. Supervised fine-tune on 25k labels: 18 classes, class-balanced/focal loss with CONFLEARN
   soft_conflict weights, 5 C1 outer folds, inner-fold early stopping (never outer), fixed seeds.
4. Save /kaggle/working: seqp_oof_probs.parquet (25,000x22), seqp_test_probs.parquet
   (15,000x20), seqp_metrics.csv, seqp_per_class.csv, seqp_fold_metrics.csv, SEQP_report.md,
   config. Deterministic flags documented.
5. Local smoke test on a small sample before pushing. Push kernel, poll until QUEUED/RUNNING,
   report slug/URL + output download command. Do not wait for full completion.

LOCAL FOLLOW-UP (later): download outputs, evaluate ensemble-add + Section5 + sequence rescue
vs 0.3844, candidate only if CI-supported; do not overwrite outputs/submission.csv here.

CONSTRAINTS
- Pretraining uses pings only (label-free); fine-tune labels are TRAIN-only; no test/unlabelled
  labels; no sample_submission labels; no external AIS; no leaderboard tuning.
- Private dataset/kernel; token never exposed.

DELIVERABLES
- work/scripts/seq_pretrain_kernel.py, work/kaggle/seq-pretrain/kernel-metadata.json,
  work/reports/SEQP_report.md (architecture, pretraining, fold metrics, caveats, kernel URL),
  INDEX rows. Commit code/report/spec; no data/credentials.

FINISH (exactly once): worker_done with kernel URL/slug/status and download command.
