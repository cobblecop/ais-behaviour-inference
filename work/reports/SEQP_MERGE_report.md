# SEQP-MERGE — pretrained sequence model as an ensemble member (evaluated; not adopted)

**Status:** kernel `noelsams/dark-fleet-seq-pretrain` **COMPLETE**. Downloaded and evaluated.
The pretrained sequence model improves the weaker base but **does not beat the current live
submission (Section 5, 0.3844) with a bootstrap CI excluding 0**, so **no candidate submission was
written** and `outputs/submission.csv` is untouched.

- Kernel URL: https://www.kaggle.com/code/noelsams/dark-fleet-seq-pretrain
- Spec: `work/specs/SEQ_PRETRAIN_MERGE_spec.md` · Seed **20261210** · bootstrap 1,000.

## Headline

| model | OOF macro-F1 | note |
|---|---|---|
| ensemble_add_weighted (base) | **0.3791** | reference |
| seqp alone (pretrained) | **0.3316** | prior supervised SEQ was 0.3205 (+0.0111) |
| plain nested add (base⊕seqp) | **0.3856** | beats base, not Section 5 |
| Section 5 nested-tuned (current best) | **0.3844** | live reference |
| Section 5 + per-class seqp blend | **0.3876** | CI vs 0.3844 spans 0 |
| Section 5 + selective rescue-only | **0.3839** | below 0.3844 |

## Bootstrap (paired, 1,000, seed 20261210)

| comparison | Δ | 95% CI | P(Δ>0) | verdict |
|---|---:|---|---:|---|
| plain add vs base | +0.00654 | [+0.00161, +0.01180] | 0.994 | CI excludes 0, but base ≠ current best |
| plain add vs Section 5 | +0.00121 | [−0.00374, +0.00570] | 0.684 | **CI spans 0** |
| Section 5 + per-class blend vs Section 5 | +0.00318 | [−0.00177, +0.00778] | 0.904 | **CI spans 0** |
| selective rescue-only vs Section 5 | −0.00054 | [−0.00345, +0.00193] | 0.359 | CI spans 0 |

Adoption requires beating the **current** best (0.3844) with a CI excluding 0; none of the
seqp-augmented variants do. **Decision: not adopted.**

## Per-class movers (bootstrap, |Δ| ≥ 0.02, augmented vs Section 5)

| class | Section5 F1 | seqp-aug F1 | Δ | 95% CI |
|---|---:|---:|---:|---|
| rescue_assist | 0.2410 | 0.3128 | +0.0719 | [+0.0127, +0.1366] |
| drifting_breakdown | 0.3562 | 0.3352 | −0.0210 | [−0.0466, +0.0026] |

Only `rescue_assist` is a clear, CI-supported per-class win; it is outweighed at the macro level
by other classes once per-class weights are tuned, leaving the overall gain inside noise.

## Pretraining evidence

- Encoder pretrained 20 epochs, masked step+channel reconstruction on all **65,000** tracks
  (label-free); masked-MSE 0.0262 → 0.0150. Fine-tune early-stop epochs per fold
  `[11, 13, 12, 7, 10]`.
- seqp per-fold OOF macro-F1: 0.340 / 0.331 / 0.314 / 0.315 / 0.301.

## What was checked

- `seqp_oof_probs.parquet` 25,000×22, `seqp_test_probs.parquet` 15,000×20; y/fold aligned to base.
- Section 5 OOF reconstructed exactly (0.3844), base 0.3791 — pipeline reproduces known anchors.
- Since `adopted=False`, `outputs/submission_seqp.csv` was **not** produced; `outputs/submission.csv`
  is unchanged.

## Label discipline

Pretraining is label-free (pings only over all 65k); fine-tune used TRAIN labels only. This merge
reads `train_labels.csv` only as the supervised target/eval reference for TRAIN ships; no
test/unlabelled labels, no `sample_submission` labels, no leaderboard, no data file modified.

## Artifacts (tracked, small)

`work/reports/seqp_merge_{metrics,bootstrap,per_class,fold_metrics,weights,params,class_bootstrap}.csv`
and `seqp_merge_output.txt`.
