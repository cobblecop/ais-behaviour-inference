# FTCT — fuel_transfer / catch_transshipment late-fusion + pairwise consistency

**Task** `task_0d48649486be` · **Dispatch** `ctx_0c55836b00a4` · **Spec** `work/specs/FTCT_spec.md`
**Seed** `20261210` · **Env** repo-local `.venv` (`uv run` / `.venv/bin/python`)
**Status:** **succeeded** — the FT/CT edge-score late-fusion boost and the label-free
pairwise-consistency rule are **evaluated and NOT adopted**. The nested OOF gain is `+0.0002`
(95% CI `[-0.00002, +0.0006]`, contains 0) and the targeted FT/CT gains are immaterial
(CT F1 `+0.0034`, FT F1 `0.0000`). `outputs/submission.csv` is **unchanged**; the Section 5 scheme
(0.3844) stays the adopted configuration.

## 1. What was tested

Extends the adopted Section 5 nested tuner (`work/scripts/section5_tune.py`, 0.3844) with two
additional per-class additive alphas on the class scores, consuming the PAIRWISE edge detector's
per-ship OOF/full-fit scores (`work/features/pairwise_ship_scores.parquet`,
`{cls}_max`; NaN ⇒ 0 = ship has no edges):

```
S[:, fuel_transfer]        += alpha_ft * fuel_transfer_max
S[:, catch_transshipment]  += alpha_ct * catch_transshipment_max
S                          += existing per-class multipliers * p_c  and  alpha_rescue * ovr_rescue_assist
```

Everything is fitted by the same coordinate ascent (fixed geometric multiplier grid `[0.4, 2.5]`,
`LAMBDA = 0.02` log-space shrinkage, 4 sweeps), with `alpha_rescue ∈ {0,.1,.2,.3,.4,.6}` and
`alpha_ft, alpha_ct ∈ {0,.1,...,2.0}`. The script is `work/scripts/ftct_fusion.py`.

**Pairwise consistency (step 2).** For "high-confidence FT/CT pairs" it enforces the class on both
endpoints **from predicted scores only, no labels**: a ship is flipped to `fuel_transfer`
(resp. `catch_transshipment`) when its own edge score and at least one of its 1 km-edge partners'
scores both exceed a threshold `tau`, using the `pairwise_edges.parquet` adjacency. `tau_ft, tau_ct`
are chosen on folds ≠ k and applied to fold k (label use only to *score* the rule). Because there is
no pair-level *score* table for all splits, the rule uses both ships' ship-level FT/CT edge scores on
the real edge graph — documented here as the **proxy** the spec allows.

## 2. FT/CT edge-score discriminative power (predictions vs TRAIN labels)

| class | positives | ships w/ edges (of 25,000) | AP (all, 0-fill) | AP (within edges) |
|---|---:|---:|---:|---:|
| fuel_transfer | 634 | 1,957 | **0.2169** | **0.7355** |
| catch_transshipment | 595 | 1,957 | **0.1964** | **0.6208** |

The edge scores are strongly informative *among ships that have edges* (AP 0.74 / 0.62 vs. base
rates 0.087 / 0.024), but 92% of ships have no edges, so globally the score is sparse — this bounds
the achievable late-fusion lift.

## 3. Nested OOF table (E2 — fit on folds ≠ k, evaluate on fold k)

| fold | base argmax | Section 5 | FTCT boost | +consistency |
|---:|---:|---:|---:|---:|
| 0 | 0.3834 | 0.3848 | 0.3848 | 0.3848 |
| 1 | 0.3991 | 0.4098 | 0.4098 | 0.4098 |
| 2 | 0.3813 | 0.3838 | 0.3842 | 0.3842 |
| 3 | 0.3644 | 0.3694 | 0.3701 | 0.3701 |
| 4 | 0.3597 | 0.3654 | 0.3654 | 0.3654 |
| **OOF** | **0.3791** | **0.3844** | **0.3846** | **0.3846** |

Base (0.3791) and Section 5 (0.3844) are reproduced exactly. The FTCT boost adds `+0.0002` over
Section 5, in folds 2 and 3 only. **Fitted alphas:** `alpha_ft = 0` in all five folds; `alpha_ct =
1.0, 1.0, 1.0, 1.0, 0.8` (median `1.0`); `alpha_rescue` unchanged (`[.4, 0, .6, .3, .6]`, median .4).
The rescue boost and Section-5 multipliers are unchanged (the FT/CT alphas do not displace them).

**Per-class deltas vs Section 5 (FT/CT focus):**

| class | n | Section 5 F1 | FTCT F1 | Δ |
|---|---:|---:|---:|---:|
| **catch_transshipment** | 595 | 0.3130 | **0.3164** | **+0.0034** |
| **fuel_transfer** | 634 | 0.3489 | 0.3489 | 0.0000 |
| drifting_breakdown | 757 | 0.3562 | 0.3565 | +0.0003 |
| longlining | 2086 | 0.3645 | 0.3645 | +0.0001 |
| unlicensed_fishing | 708 | 0.2710 | 0.2711 | +0.0001 |

All other classes are unchanged. The boost only nudges CT (and a handful of 1–3 row flips elsewhere);
FT gains nothing because `alpha_ft` is driven to 0 on every training fold.

## 4. Decision — paired bootstrap (1,000 resamples, seed 20261210)

| comparison | Δ mean | 95% CI | P(Δ>0) | excludes 0? |
|---|---:|---|---:|---|
| FTCT − Section 5 | +0.00021 | [−0.00002, +0.00058] | 0.865 | **no** |
| consistency − FTCT | 0.00000 | [0.00000, 0.00000] | 0.000 | **no** |

- The macro-F1 gain is **inside the noise band** (CI contains 0). It fails the adoption rule
  "improves with a CI excluding 0".
- Targeted FT/CT F1 is **not materially improved** (best is CT `+0.0034`; threshold was `0.02`).
- The pairwise-consistency rule is **inert**: on every fold `tau` is driven to the disabled value
  (`1.01`), because enforcing class labels on high-confidence pairs never beat the boosted argmax
  on the training folds — i.e. the thresholded two-endpoint rule over-fires relative to the
  already-boosted probabilities. `delta = 0.0000`, not adopted.

**Verdict: neither the FT/CT late-fusion boost nor the pairwise-consistency rule is adopted.**
`outputs/submission.csv` is left exactly as produced by Section 5 (md5 `3c12d56f23ce9f158bf1ac1856807e42`);
no `submission_pre_ftct.csv`/`submission_ftct.csv` is promoted. This matches the Section-5 finding
that FT/CT signals are already folded into the base model and the pairwise detector's edge coverage
is too sparse to move a macro-F1 that spans 18 classes.

## 5. Determinism & hashes (two runs, byte-identical)

Inputs: `ensemble_add_weighted_oof_probs.parquet` `c7bd513f…`; `…_test_probs.parquet` `d3fbf201…`;
`ovr_ship_scores.parquet` `544063bd…`; `pairwise_ship_scores.parquet` `282af2ad…`;
`pairwise_edges.parquet` `51c4fbd6…`. Run 1 vs run 2 md5-identical for every output below.

Tracked outputs (all written by `work/scripts/ftct_fusion.py`):
`work/reports/ftct_metrics.csv`, `ftct_fold_metrics.csv`, `ftct_per_class.csv`,
`ftct_params.csv`, `ftct_bootstrap.csv`, `ftct_score_ap.csv`, `ftct_consistency.csv`,
`ftct_output.txt`.

| file | md5 |
|---|---|
| ftct_metrics.csv | `ebe797e9a45e9901d87b905ddccecb41` |
| ftct_bootstrap.csv | `0eec96a54cb9f2d83b5138d6a976f83a` |
| ftct_params.csv | `813343f7ed66492e51f3c110f8c83a87` |
| ftct_per_class.csv | `3380d3661f956bf28af4527f2095413b` |
| ftct_score_ap.csv | `a79536559ad7321daa51870888fcd1ab` |
| ftct_fold_metrics.csv | `39340012914d1f1e8bd87fb28807e81d` |
| ftct_consistency.csv | `aaf6468f5b41226b3cc5efab18887e9b` |
| ftct_output.txt | `9f6e44c732ea9e6cfdddca183c452450` |

## 6. E1–E10 audit

- **E1 (as-of):** no new side-table joins; only frozen predictions are combined.
- **E2 (nested):** every tuned quantity (multipliers, rescue alpha, FT/CT alphas, consistency tau)
  is fitted on folds ≠ k and applied to fold k; the test rule uses per-fold medians only. No
  full-OOF or leaderboard tuning drives any decision (full-OOF fits are printed only as reference).
- **E3 (pair discipline):** consistency uses partner *edge scores* (predictions), never partner
  labels; no label is used to apply a rule.
- **E6/E7/E8:** untouched (no feature building here).
- **E9 (never use sample_submission labels / leaderboard):** not used; `sample_submission.csv` is
  read only for `id` ordering in the (untriggered) submission writer.
- **E10 (audit):** this section. No new deviation from the E1-E10 block.
- **Label discipline:** `train_labels.csv` is used only as the supervised target and TRAIN eval
  reference; the FT/CT edge scores are detector **predictions**; no test/unlabelled label; no raw
  data file modified.

**W-FTCT-1 (waiver note):** the pairwise-consistency rule could not be driven by a pair-level score
table for BB/test edges (only ship-level edge scores and the label-free edge graph exist), so it was
implemented on ship-level FT/CT edge scores over the real edge adjacency — the proxy the spec
explicitly permits — and then rejected because it never improved the nested OOF.
