# SEQ-S5 — sequence-augmented Section 5 (end-to-end nested re-tune; rejected)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210`
**Status:** **evaluated, NOT adopted — no candidate submission written.** Folding the sequence
model into the full Section 5 tuner improves the nested OOF point estimate (**0.3885** vs
**0.3844**, Δ +0.0041) and the rescue-only selective variant gives **0.3879** (Δ +0.0035), but both
paired-bootstrap CIs **include 0** ([−0.0021, +0.0099] and [−0.0010, +0.0076]), so the adoption
rule is not met. `outputs/submission.csv` is untouched and no
`outputs/submission_seq_s5.csv` was written. The one CI-supported class gain
(`rescue_assist` +0.1311 F1) is reported below but does not carry the macro metric.

---

## Method (E2 nested)

Outer = C1 folds. For outer fold *k*, coordinate ascent on folds ≠ *k* fits, **per class c**:

```
score_c = w_c · ( (1 − β_c) · P_base_c + β_c · P_seq_c )        # β_c ∈ {0,.1,…,1}
score_rescue += α · ovr_rescue_assist                            # α ∈ {0,.1,…,0.6}
```

with the same multiplier grid `[0.4, 2.5]` and log-space L2 shrinkage (`λ=0.02`) as
`section5_tune.py`, 4 sweeps. Fold *k* is scored only with the fold-*k*-fitted parameters → the
augmented Section 5 OOF. The test rule is the elementwise median of the per-fold parameters. This
is the end-to-end test the earlier merge (`SEQ-MERGE`) skipped: the multipliers are re-fitted *on
the blended probabilities*, not applied afterwards.

Reconstructed Section 5 baseline from `section5_multipliers.csv` reproduces **0.3844** exactly.

## Results

| model | nested OOF macro-F1 |
|---|---:|
| ensemble_add_weighted argmax (base) | 0.3791 |
| Section 5 nested-tuned (live) | 0.3844 |
| **sequence-augmented Section 5 (per-class blend)** | **0.3885** |
| sequence-augmented, **selective** (rescue column only) | 0.3879 |

| fold | α | Section 5 | augmented | selective |
|---:|---:|---:|---:|---:|
| 0 | 0.0 | 0.3848 | 0.3980 | 0.3875 |
| 1 | 0.0 | 0.4098 | 0.4080 | 0.4122 |
| 2 | 0.0 | 0.3838 | 0.3849 | 0.3820 |
| 3 | 0.0 | 0.3694 | 0.3854 | 0.3758 |
| 4 | 0.0 | 0.3654 | 0.3560 | 0.3705 |

α converged to 0 in every fold — once the sequence blend is available, the per-class β (notably on
`rescue_assist`) subsumes the old OVR rescue boost.

**Paired bootstrap (1,000, seed 20261210) vs Section 5:**

| comparison | Δ | CI lo | CI hi | p(Δ>0) |
|---|---:|---:|---:|---:|
| augmented vs Section 5 | +0.00412 | −0.00211 | +0.00991 | 0.918 |
| selective (rescue-only) vs Section 5 | +0.00347 | −0.00101 | +0.00762 | 0.940 |

Neither CI excludes 0 → **not adopted**.

## Per-class (base → Section 5 → augmented; Δ vs Section 5)

| class | n | s5 F1 | aug F1 | Δ |
|---|---:|---:|---:|---:|
| **rescue_assist** | 97 | 0.2410 | **0.3721** | **+0.1311** |
| identity_swap | 78 | 0.1205 | 0.1429 | +0.0224 |
| rendezvous_wait | 1009 | 0.3782 | 0.3901 | +0.0119 |
| research_survey | 1090 | 0.1921 | 0.2011 | +0.0090 |
| catch_transshipment | 595 | 0.3130 | 0.3192 | +0.0062 |
| **at_anchor** | 2837 | 0.6534 | 0.6317 | **−0.0216** |
| **drifting_breakdown** | 757 | 0.3562 | 0.2957 | **−0.0605** |
| purse_seining | 1723 | 0.7166 | 0.7051 | −0.0114 |
| going_dark | 579 | 0.3104 | 0.2977 | −0.0127 |
| (others) | — | — | — | ≤ ±0.006 |

**Per-class bootstrap (1,000, seed 20261210) — the classes that move ≥ 0.02:**

| class | s5 F1 | aug F1 | Δ | CI | p(Δ>0) |
|---|---:|---:|---:|---|---:|
| **rescue_assist** | 0.2410 | 0.3721 | **+0.1311** | **[+0.0511, +0.2100]** | **1.000** |
| identity_swap | 0.1205 | 0.1429 | +0.0224 | [+0.0000, +0.0718] | 0.627 |
| at_anchor | 0.6534 | 0.6317 | −0.0216 | [−0.0303, −0.0148] | 0.000 |
| drifting_breakdown | 0.3562 | 0.2957 | −0.0605 | [−0.0872, −0.0343] | 0.000 |

The sequence model is a genuinely better `rescue_assist` detector (its random-walk/tow signature is
visible in raw step sequences) — a CI-supported **class-level** gain. But it significantly *hurts*
`drifting_breakdown` and `at_anchor`, and the macro-level delta is not distinguishable from the
live scheme. The selective (rescue-only) variant removes the losses but the rescue gain alone is
too small against macro-F1 noise (CI still spans 0).

## Decision

**Not adopted.** The end-to-end augmented Section 5 is better only pointwise; neither the full nor
the selective variant has a CI excluding 0 vs **0.3844**, so no `outputs/submission_seq_s5.csv` is
written and `outputs/submission.csv` is unchanged. If a future run wants the rescue gain, the
selective rescue-only blend is the recommended form (it beats Section 5 in folds 1 and 4 and never
loses the rescue class), but it needs a larger/denser evaluation to clear the macro CI.

## Reproduction and hashes

- Script: `work/scripts/seq_s5.py` (RNG-free except fixed-seed bootstrap). Two runs are
  **byte-identical** across `seq_s5_metrics.csv`, `seq_s5_per_class.csv`, `seq_s5_fold_metrics.csv`,
  `seq_s5_bootstrap.csv`, `seq_s5_params.csv`, `seq_s5_class_bootstrap.csv` (md5-checked).
- Inputs: base `c7bd513f…`, seq OOF `1f556ba9…`, seq test `42308eb7…`,
  `section5_multipliers.csv` `9564c15f…`, `ovr_ship_scores.parquet` `544063bd…`.

## E1–E10 audit (SEQ-S5 scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | sequence + base probs from frozen artifacts; no new raw feature |
| E2 nested cross-fitting | **PASS** | β_c, w_c, α fitted on folds ≠ k only; Section 5 baseline reconstructed from its per-fold params; median test rule |
| E3 pair-label discipline | **N/A** | no pair features |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run byte-identical |
| E5 Kaggle privacy | **PASS** | no Kaggle access in this task; sequence probs already committed as artifacts |
| E6–E8 | **PASS** | inherited (sentinels, dedup, balanced weights); blend is probability-only |
| E9 no sample_submission/leaderboard | **PASS** | sample_submission read only inside the skipped candidate writer; no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-SEQ5-1 |

**Waiver W-SEQ5-1:** sequence probabilities are model predictions (label-free inputs); no
test/unlabelled labels used; no data modified.

## Deliverables

| path | content |
|---|---|
| `work/scripts/seq_s5.py` | joint nested β_c/w_c/α tuner + selective rescue variant + guarded candidate writer |
| `work/reports/SEQ_S5_report.md` | this report |
| `work/reports/seq_s5_{metrics,per_class,fold_metrics,bootstrap,params,class_bootstrap}.csv` | tracked metrics |
| `work/reports/seq_s5_output.txt` | run transcript |