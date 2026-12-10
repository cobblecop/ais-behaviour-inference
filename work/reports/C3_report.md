# C3 — Noisy-label evaluation harness

Task: `task_24b6d7e30d7f` / dispatch `ctx_40df547b8452`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (python 3.12.13, pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1,
lightgbm 4.7.0, xgboost 3.4.1). Seed **20261210** everywhere — every ensemble member, the folds
and the diagnostics use that one seed (version 1 of this harness used `SEED+1` = 20261211 for the
second LightGBM member; corrected in **C3-FIX**, see `C3_FIX_report.md`).
Status: **succeeded**.

> **C3-FIX** (`task_0688b7da3335`): the second LightGBM member now uses seed **20261210** (was
> `SEED+1`), diversity comes from hyper-parameters, and XGBoost takes all 36 features via native
> categoricals. All numbers below are regenerated; clean-subset discipline is unchanged. See
> `work/reports/C3_FIX_report.md`.

> ## ⚠️ LABEL USE — authorised scope (E10 **W-C3-1**)
> `train_labels.csv` is used **only** as (i) the supervised target and (ii) the evaluation
> reference, for **TRAIN ships only**. It is never a feature, prior or threshold. The clean subset
> is **diagnostic/optimistic** and is **never** used for model selection, tuning or training —
> settings are compared on **standard OOF macro-F1 only**. No unlabelled/test labels are used or
> inferred; no `sample_submission.csv` labels, no leaderboard, no external data, no token, no
> submission. No `*.parquet`/`*.csv` data file was modified (MD5s in §8).

Script: `work/scripts/c3_noisy_eval.py` · raw log `work/reports/c3_output.txt`

---

## 1. What the harness does

1. **Features are gated by the committed C2 manifest** — 11 `KEEP` (as-is) + 25 `RELATIVISE`
   = **36 features**; the 15 `DROP` rows are never touched (no raw lat/lon, no raw port/sector/zone
   ids, no raw weather, no month/day, no `owner_fleet_size`, no `has_imo`).
   `flag_code` / `vessel_type_code` enter as **categorical**.
2. **`RELATIVISE` is applied per fold, per sea**: 101-quantile breakpoints are fitted on the
   fold's **training** ships for the AS mapping and on the label-free BB pool
   (unlabelled+test) for the BB mapping, then applied by `np.interp`. The raw value never enters a
   model, and no statistic from the validation fold is used (E2/W3).
3. **No random splits.** The 5 folds are `work/reports/c1_folds_primary.csv`
   (`StratifiedGroupKFold`, capped encounter+owner components), 5,000 train ships per fold. Every
   OOF prediction comes from models that never saw that fold — no in-sample prediction anywhere.
4. **Ensemble** — soft-vote mean of three 18-class probability vectors, **all three at seed
   20261210** and **all three using all 36 features**:
   * LightGBM A — lr 0.10, 15 leaves, feature_fraction 0.8, subsample 0.9, min_child 20, max_bin 255
   * LightGBM B — lr 0.07, 31 leaves, feature_fraction 0.6, subsample 0.7, min_child 40, max_bin 63
   * XGBoost `hist` — depth 4, lr 0.1, subsample 0.9, colsample 0.8, **`enable_categorical=True`**
     so `flag_code` / `vessel_type_code` are consumed as native categoricals (nothing dropped)

   Diversity comes from the hyper-parameters and the learner family, **not** from perturbing the
   seed (single-project-seed policy). **Balanced** class weights are computed **inside each
   training fold** (E8: balanced, never empirical-prior weighting).
5. **Owner-derived features are not in the matrix at all**, so the `c1_owner_fold_guard.csv`
   masking requirement is satisfied by construction (the guard file is not needed).

## 2. Two pre-registered settings, selected on standard OOF macro-F1 only

| setting | weights | standard OOF macro-F1 | clean F1 @p=0.5 | clean F1 @p=0.7 | clean F1 @p=0.8 |
|---|---|---:|---:|---:|---:|
| **S1_balanced** (selected) | balanced | **0.3160** | 0.9444 (n=6,501; 26.0 %) | 0.8333 (n=2,515; 10.1 %) | 0.6111 (n=1,375; 5.5 %) |
| S2_uniform | none | 0.2968 | 0.9444 (n=9,989; 40.0 %) | 0.8333 (n=4,270; 17.1 %) | 0.6111 (n=2,720; 10.9 %) |

Selection rule was fixed before the run: **highest standard OOF macro-F1** → S1_balanced.
The clean-subset columns were read afterwards and played no part in the choice.

**The clean subset is diagnostic and optimistic.** It is the subset of ships the ensemble already
finds easy (models agree on the given label and are confident), so its macro-F1 (0.61–0.94) is a
*ceiling-looking* number, not a generalisation estimate. It must never be used to select, tune or
train; standard OOF macro-F1 (0.3160) is the only selection metric in this harness.

## 3. Per-class OOF performance (selected setting, all 25,000 train ships)

| label | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| at_anchor | 2837 | 0.5680 | 0.5682 | 0.5681 |
| cargo_transit | 4441 | 0.5571 | 0.5769 | 0.5668 |
| catch_transshipment | 595 | 0.2291 | 0.2437 | 0.2362 |
| drifting_breakdown | 757 | 0.3204 | 0.3487 | 0.3340 |
| fuel_transfer | 634 | 0.3256 | 0.3107 | 0.3180 |
| going_dark | 579 | 0.1723 | 0.2211 | 0.1936 |
| gps_spoofing | 459 | 0.2651 | 0.2397 | 0.2517 |
| identity_swap | 78 | 0.5000 | 0.0128 | 0.0250 |
| longlining | 2086 | 0.2760 | 0.2138 | 0.2410 |
| mpa_fishing | 542 | 0.1569 | 0.2085 | 0.1791 |
| purse_seining | 1723 | 0.6293 | 0.8375 | 0.7186 |
| rendezvous_wait | 1009 | 0.3235 | 0.3142 | 0.3188 |
| rescue_assist | 97 | 0.2778 | 0.0515 | 0.0870 |
| research_survey | 1090 | 0.1416 | 0.1202 | 0.1300 |
| sanctions_tanker | 438 | 0.3129 | 0.2215 | 0.2594 |
| tanker_transit | 3461 | 0.4505 | 0.4704 | 0.4602 |
| trawling | 3466 | 0.7350 | 0.5707 | 0.6425 |
| unlicensed_fishing | 708 | 0.1269 | 0.2105 | 0.1583 |
| **macro** | 25,000 | — | — | **0.3160** |

Structure: the four high-support, behaviour-distinct classes carry the score; the rare and
pair-defined classes (`identity_swap` 78, `rescue_assist` 97) are essentially unlearned —
`identity_swap` gets 1 of 78 right, which is what a threshold-free argmax does with 78 samples and
no pairwise reasoner (E3 keeps pair labels out of this harness entirely). This is the *expected*
behaviour of a weak baseline and is exactly why the harness reports macro-F1 rather than accuracy.

## 4. Noise estimate (confident-learning style, diagnostic)

Per-class joint of given vs predicted (`work/reports/c3_noise_estimate.csv`), selected setting:

| given | n | off-diagonal | est. error rate | dominant confusion |
|---|---:|---:|---:|---|
| at_anchor | 2837 | 1225 | 0.432 | rendezvous_wait (610) |
| cargo_transit | 4441 | 1879 | 0.423 | tanker_transit (1597) |
| catch_transshipment | 595 | 450 | 0.756 | longlining (104) |
| drifting_breakdown | 757 | 493 | 0.651 | at_anchor (369) |
| fuel_transfer | 634 | 437 | 0.689 | at_anchor (305) |
| going_dark | 579 | 451 | 0.779 | unlicensed_fishing (107) |
| gps_spoofing | 459 | 349 | 0.760 | tanker_transit (223) |
| identity_swap | 78 | 77 | 0.987 | tanker_transit (31) |
| longlining | 2086 | 1640 | 0.786 | purse_seining (669) |
| mpa_fishing | 542 | 429 | 0.791 | longlining (86) |
| purse_seining | 1723 | 280 | 0.163 | longlining (236) |
| rendezvous_wait | 1009 | 692 | 0.686 | at_anchor (493) |
| rescue_assist | 97 | 92 | 0.949 | drifting_breakdown (52) |
| research_survey | 1090 | 959 | 0.880 | trawling (388) |
| sanctions_tanker | 438 | 341 | 0.778 | cargo_transit (247) |
| tanker_transit | 3461 | 1833 | 0.530 | cargo_transit (1569) |
| trawling | 3466 | 1488 | 0.429 | longlining (322) |
| unlicensed_fishing | 708 | 559 | 0.789 | longlining (130) |

Pooled off-diagonal share = **0.5470 (13,674 / 25,000)**.

**Read this carefully — it is an upper bound, not a mislabel rate.** It is dominated by *model
error* at macro-F1 0.3160, not by label noise; a better model shrinks it toward the true noise
level. The task brief states label noise is ~10 %, and nothing here estimates that: our models are
too weak to separate "model is wrong" from "label is wrong". The one band where model error is
smallest — **unanimous models and p ≥ 0.90** (n = 773, 3.1 % of ships) — has a conflict share of
**0.0880**, which is the only number in this report that is plausibly of the same order as the
stated noise level, and even that is still contaminated.

`work/reports/c3_likely_mislabels.csv` (**DIAGNOSTIC-ONLY**, 13,674 rows, train ships only,
columns `ship_id, given_label, predicted_label, confidence, models_giving_given_label,
models_agreeing_with_prediction, note`) is sorted by confidence. 643 rows are conflicts at
confidence ≥ 0.7; 4,961 are conflicts where all three models agree with the *prediction*.
**It is not a relabelled training set** and must never be imported as a feature, prior or
threshold (E2/E9/W-C3-1).

## 5. Leakage caveats (the reason this harness exists)

1. **The clean subset is optimistic by construction** — it conditions on the model being confident
   *and* correct-ish, so it can only look better than the population. Reported, never optimised.
2. **Selection used standard OOF macro-F1 only.** The clean-subset numbers were produced after the
   choice and are printed side by side for transparency, per the spec.
3. **No label-derived feature, prior or threshold enters the pipeline.** The only label-derived
   objects are (a) in-fold balanced weights, (b) the metrics, (c) the diagnostic CSVs.
4. **Folds are C1's primary StratifiedGroupKFold**, so encounter/owner components never straddle
   train and validation. Random splits would inflate everything here.
5. **Relativisation is per fold and per sea**; no validation-fold statistics leak into the
   transform.
6. **The ensemble is deliberately weak and small** (150 trees per model, 36 features, no pairwise
   reasoner, no threshold tuning). Its job is to make the harness runnable and comparable, not to
   be a good model — the C3 deliverable is the measurement protocol.
7. **Every member sees all 36 features** (C3-FIX). XGBoost consumes `flag_code` /
   `vessel_type_code` through `enable_categorical=True` rather than having them dropped, so the
   three members are not silently comparing 34- and 36-feature views.
8. **One seed (20261210) for every member.** Member diversity is a hyper-parameter property
   (§1.4). Version 1 of this harness used `SEED+1` for the second LightGBM member, which violated
   the single-project-seed policy; C3-FIX removed it and regenerated every number here.

## 6. Reusable interface

```
.venv/bin/python work/scripts/c3_noisy_eval.py
```
writes, deterministically (two runs byte-identical):
`c3_metrics.csv` (per-setting table), `c3_per_class.csv`, `c3_noise_estimate.csv`,
`c3_likely_mislabels.csv` (DIAGNOSTIC), `c3_output.txt` (full log),
`c3_oof_probs.parquet` (25,000 × 21 OOF probability table, gitignored, label-derived diagnostic).

Adding a candidate setting = one row in the `settings` tuple (`name, weighted`); the selection
metric is always standard OOF macro-F1. Any future model must keep the manifest gate and the C1
folds to stay comparable.

## 7. E1–E10 audit

| gate | touched? | how |
|---|---|---|
| **E1 as-of** | **respected** | features come from the C2 matrix, whose as-of `port_calls` filter (`departure < track_start`) and static-only registry joins are unchanged; no side-table value is added in C3 |
| **E2 nested cross-fitting** | **partially exercised** | outer folds = C1 primary; **in-fold** balanced weights and **per-fold** relativisation, so no validation statistic is used; the cleaner/noise matrix is *diagnostic only* and is not fed back into any model. Nested inner-fold cleaning is left to the modelling workstream |
| **E3 pair-label discipline** | **respected** | no pair labels, no partner labels, no encounter features in this harness; `fuel_transfer` / `catch_transshipment` / `identity_swap` / `rescue_assist` are treated as plain classes only |
| **E4 reproducibility** | **met** | two consecutive runs byte-identical (§8); script committed; env pinned |
| **E5 Kaggle privacy** | honoured | no token, no upload, no external data |
| **E6 sentinel masking** | inherited | sentinels masked inside the C2 matrix build |
| **E7 duplicate aggregation** | inherited | `n_raw`/`n_dedup`/`dup_share` are dedup-aware; ping rates use dedup counts |
| **E8 uniform/balanced weights** | **applied** | in-fold "balanced" weights only; the uniform-weight contrast is the second setting; **no** empirical-prior weighting, no label smoothing |
| **E9 no sample_submission/LB** | **honoured** | never read; no submission written |
| **E10 audit log** | **this table + W-C3-1** | labels used only as TRAIN target/evaluation reference |

## 8. Determinism and integrity

Two consecutive runs, byte-identical (`md5sum` + `cmp`):

```
0fb5cc6438b793478109d4eca723e294  work/reports/c3_metrics.csv
929e47682bc8c27ffdf52f5755ca1040  work/reports/c3_per_class.csv
52603cc72017f4095296d61b83706d3e  work/reports/c3_noise_estimate.csv
2a08d9065cfee6545a7d08867151281e  work/reports/c3_likely_mislabels.csv
ea360b0e5cc888e71d2245d7848702e4  work/reports/c3_output.txt
```

Data MD5s (unchanged vs the A1 baseline):

```
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
35c12ee6449dc2ef4565099bb87d2e03  train_labels.csv   (read-only, never written)
```

## 9. Folded-in C2 cleanup (item 7)

`frac_in_mpa` was removed from `ALREADY_RELATIVE` in
`work/scripts/c2_adversarial_validation.py`. It was **dead code**: the point-mass rule runs
before that branch, so the feature was already classified RELATIVISE (coarse buckets). Verified
cosmetic — the C2 manifest and C2 log MD5s are **unchanged** after the edit and a full re-run.

## 10. Changes made by C3-FIX (and how they touch this report)

C3-FIX (`task_0688b7da3335`, commit after `6b4c5ee`, see `work/reports/C3_FIX_report.md`) changed
three things in this harness, all already reflected in the numbers above:

1. **Single seed.** The second LightGBM member used `SEED+1` (20261211); it now uses `SEED`. Member
   diversity comes from hyper-parameters. The "seed everywhere" statement at the top of this report
   was false before that fix and is true now.
2. **Categorical parity.** XGBoost previously saw 34 of 36 features (the two registry codes were
   dropped); it now consumes both via `enable_categorical=True`, so all three members use all 36.
3. **Regenerated outputs.** Standard OOF macro-F1 moved 0.3176 → **0.3160** (S1) and 0.2980 →
   **0.2968** (S2) as a direct consequence of (1) and (2); every table, MD5 and the mislabel count in
   this report is from the post-fix run. The clean-subset discipline is unchanged: selection is on
   standard OOF macro-F1 only, and the p ≥ 0.8 column is a small-subset diagnostic (~1/18
   quantisation) rather than a stable measurement.

## 11. Files changed

- `work/scripts/c3_noisy_eval.py` — new harness.
- `work/reports/C3_report.md` — this report.
- `work/reports/c3_output.txt`, `c3_metrics.csv`, `c3_per_class.csv`,
  `c3_noise_estimate.csv`, `c3_likely_mislabels.csv` (DIAGNOSTIC-ONLY) — new outputs.
- `work/scripts/c2_adversarial_validation.py` — `frac_in_mpa` removed from `ALREADY_RELATIVE`.
- `work/audit/E10_waivers.md` — **W-C3-1** recorded.
- `work/INDEX.md` — C3 rows.
- `.gitignore` — whitelists the four C3 CSVs (they are `*.csv` and otherwise ignored).

## 12. What is left

- The harness is in place; the next modelling workstream should plug better models into the same
  gate (C2 manifest + C1 folds) and report the same two numbers side by side.
- **Do not** treat the clean-subset F1 (0.61–0.94) as an expected leaderboard score, and **do not**
  train on `c3_likely_mislabels.csv`: with a 0.3160 macro-F1 model, most of those "conflicts" are
  model errors, not mislabels.
- A trustworthy label-noise estimate needs a materially better model than this baseline; until
  then the only defensible statement is the unanimous-and-confident conflict share (0.0880 on 3.1 %
  of ships), and even that is contaminated.
