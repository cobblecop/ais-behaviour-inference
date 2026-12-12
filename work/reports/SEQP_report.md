# SEQ-PRETRAIN — self-supervised pretraining on all 65k + supervised fine-tune

**Status:** kernel `noelsams/dark-fleet-seq-pretrain` **COMPLETE** (version 1) on Kaggle GPU.
Pretrained sequence model alone: **OOF macro-F1 = 0.3316** (top-1 0.4197), up from the prior
supervised SEQ 0.3205. Its ensemble evaluation is in `work/reports/SEQP_MERGE_report.md`
(not adopted vs the current 0.3844; CIs span 0).

- Kernel URL: https://www.kaggle.com/code/noelsams/dark-fleet-seq-pretrain
- Slug: `noelsams/dark-fleet-seq-pretrain` · private, script kernel, GPU on, internet off.
- Spec: `work/specs/SEQ_PRETRAIN_spec.md` · Seed: **20261210**.

## Assets

| kind | ref | note |
|---|---|---|
| pings (train/test/unlabelled) | `noelsams/dark-fleet-group8-data` | label-free sequence inputs |
| labels / folds / weights | `noelsams/dark-fleet-seq-labels` | `train_labels.csv`, `c1_folds_primary.csv`, `conflearn_cleaned_labels.csv` |
| kernel | `noelsams/dark-fleet-seq-pretrain` | new private kernel, `dataset_sources` = both above |

Token read only from `~/.kaggle/access_token` via `KAGGLE_API_TOKEN` in the shell; never printed,
copied, logged or committed.

## Representation (same 11 channels as SEQ / Group 8)

Per-ship consecutive-ping **step** features, deduped on `(ship_id, ts)`, deterministically sorted,
subsampled to **L = 64** evenly spaced steps (zero-padded with an explicit mask):

`dt, step distance, dsog, d_cog, heading-COG diff (511 sentinel masked), sog-current, receiver
code, rssi, dist_shore, depth, nav_status` — all clipped/normalised to ~[0,1] or [-1,1].

## Stage 1 — self-supervised pretraining (label-free, all 65k tracks)

- Pool: train (25k) + unlabelled (25k) + test (15k) = **65,000** tracks; pings only, no labels.
- Objective: **masked step + channel reconstruction**. Per batch, mask whole steps
  (`p_step=0.15`) and single channels (`p_chan=0.10`); masked entries are zeroed at the input and
  the decoder reconstructs the original 11-channel steps at masked positions (masked MSE, valid
  steps only).
- Encoder: `Conv1d(11→96, k=5) → BN → ReLU → Conv1d(96→96, k=3) → BN → ReLU →
  BiGRU(96 → 2×96)` per-step states; pretrain head = `Linear(192 → 11)`.
- AdamW (lr 1e-3, wd 1e-4), grad clip 3.0, batch 256, **20 epochs** (time-budget guarded).
  Fixed `torch`/`numpy` seeds and a fixed CPU generator for the pretraining shuffle.

## Stage 2 — supervised fine-tune (TRAIN labels only, 25k)

- Reuse the pretrained encoder weights; add **additive-attention pooling** →
  `MLP(192→128→18)`, dropout 0.3.
- Loss: weighted cross-entropy, class-balanced weights × CONFLEARN `soft_conflict` sample weights
  (TRAIN rows only). AdamW (lr 8e-4, wd 1e-4), grad clip 3.0, batch 256.
- **Protocol:** 5 C1 outer folds; for outer fold *k* the inner validation fold is the next C1 fold
  (never the outer fold); early stopping (patience 3, max 20 epochs) picks the best inner macro-F1
  checkpoint; the outer fold is only predicted. Test probs from a full-train fit at the **median
  best epoch** (no early stopping on test).
- The pretrained encoder is initialised identically for every fold; only the head/fine-tune
  weights differ.

## Kernel outputs (`/kaggle/working`)

- `seqp_oof_probs.parquet` — **25,000 × 22** (`ship_id, fold, y, pred, p_*`)
- `seqp_test_probs.parquet` — **15,000 × 20** (`ship_id, pred, p_*`)
- `seqp_metrics.csv`, `seqp_per_class.csv`, `seqp_fold_metrics.csv`, `SEQP_report.md`, `seqp_config.json`

## Download command (local follow-up)

```
uv run kaggle kernels output noelsams/dark-fleet-seq-pretrain -p work/kaggle/seq-pretrain-out
```

## Determinism

`torch.manual_seed(20261210)`, numpy seed, `cudnn.deterministic=True`, `cudnn.benchmark=False`,
`torch.use_deterministic_algorithms(True, warn_only=True)`, fixed epochs/batches and a seeded
CPU generator for the pretraining shuffle. GPU reduction order can still differ at the last bits
(documented in `seqp_config.json`).

## Caveats

- Only useful if a later nested ensemble-add / Section 5 / sequence-rescue beats **0.3844** with a
  CI excluding 0; the supervised SEQ kernel reached 0.3205 standalone. Do **not** overwrite
  `outputs/submission.csv` on the strength of this alone.
- Pretraining is label-free; fine-tune labels are TRAIN-only; no test/unlabelled labels, no
  `sample_submission`, no leaderboard tuning, no external AIS.

## Local smoke test

Ran `SEQP_SMOKE=1` on CPU with 1,800 tracks / 2 folds / 2 epochs before pushing: full pipeline
(pretrain → fine-tune → all artifacts) completed in ~21s and produced the exact artifact schemas
(OOF ×22, test ×20). Confirms the kernel runs end-to-end; GPU run pending.
