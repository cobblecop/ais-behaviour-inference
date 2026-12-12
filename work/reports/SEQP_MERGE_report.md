# SEQP-MERGE — pretrained sequence model as an ensemble member (status: pending kernel)

**Status:** **BLOCKED on remote compute** — the upstream kernel
`noelsams/dark-fleet-seq-pretrain` is still **QUEUED** (no GPU worker assigned) after ~105 min
of polling, so `seqp_oof_probs.parquet` / `seqp_test_probs.parquet` do not exist yet and the
ensemble evaluation cannot be run on real seqp probabilities. The merge tool is built and
dry-run-validated; it is ready to execute the moment the kernel outputs land.

- Kernel URL: https://www.kaggle.com/code/noelsams/dark-fleet-seq-pretrain
- Spec: `work/specs/SEQ_PRETRAIN_MERGE_spec.md` · Seed **20261210**.

## What is ready

- `work/scripts/seqp_merge.py` — full SEQP-MERGE pipeline:
  1. seqp-alone C1 OOF macro-F1 / top-1 / per-class (cf. prior supervised SEQ 0.3205).
  2. Plain nested ensemble-add: `w_seqp ∈ [0,1]` grid 0.05 fitted on folds ≠ k; compare base 0.3791.
  3. Section 5 nested per-class blend `beta_c` + multiplier `w_c` + rescue `alpha` (coordinate
     ascent on folds ≠ k) and the selective rescue-only blend; compare 0.3844 / 0.3879.
  4. Paired bootstrap (1,000, seed 20261210) for `add_vs_base`, `aug_vs_section5`,
     `selective_vs_section5`, `aug_vs_plain_add`.
  5. Candidate `outputs/submission_seqp.csv` written **only** if a comparison CI excludes 0;
     `outputs/submission.csv` is never touched.
- `SEQP_SEQ_DIR` env override lets the seqp directory be swapped for dry runs.

## Dry-run validation (on the prior SEQ outputs, not seqp)

Pointed `SEQP_SEQ_DIR` at copies of the earlier `seq_oof_probs.parquet` / `seq_test_probs.parquet`
(identical 25k×22 / 15k×20 schemas) and ran the full pipeline. It reproduced the known prior
results **exactly**, which validates the merge logic end-to-end:

| quantity | dry-run value | expected (prior task) |
|---|---|---|
| base argmax OOF | 0.3791 | 0.3791 |
| Section 5 reconstructed OOF | 0.3844 | 0.3844 |
| plain nested add | 0.3841 | 0.3841 |
| Section 5 per-class augmented | 0.3885 | 0.3885 |
| selective rescue-only | 0.3879 | 0.3879 |

Those dry-run numbers are the **old supervised SEQ** model; they are evidence the merger works,
**not** the seqp result. The seqp numbers will differ once the pretrained model's probabilities
arrive. No candidate submission was retained from the dry run.

## Next step (when the kernel completes)

```
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
uv run kaggle kernels output noelsams/dark-fleet-seq-pretrain -p work/kaggle/seq-pretrain-out
uv run work/scripts/seqp_merge.py
```

Then read `work/reports/seqp_merge_metrics.csv` / `seqp_merge_bootstrap.csv`. Adopt the candidate
only if a CI vs 0.3844 excludes 0.

## Label discipline

Pretraining is label-free (pings only over all 65k); fine-tune used TRAIN labels only. This merge
reads `train_labels.csv` only as the supervised target/eval reference for TRAIN ships; no
test/unlabelled labels, no `sample_submission` labels, no leaderboard, no data file modified, and
`outputs/submission.csv` is never overwritten.
