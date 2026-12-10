# C3 — Noisy-label evaluation harness

Task: `task_24b6d7e30d7f` / dispatch `ctx_40df547b8452`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (python 3.12.13, pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1,
lightgbm 4.7.0, xgboost 3.4.1). Seed **20261210** everywhere, never 42/0.
Status: **succeeded**.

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
4. **Ensemble**: LightGBM (lr 0.10 / 15 leaves / ff 0.8), LightGBM (lr 0.07 / 31 leaves / ff 0.6),
   XGBoost `hist` (depth 4) — soft-vote mean of the three 18-class probability vectors.
   **Balanced** class weights are computed **inside each training fold** (E8: balanced, never
   empirical-prior weighting).
5. **Owner-derived features are not in the matrix at all**, so the `c1_owner_fold_guard.csv`
   masking requirement is satisfied by construction (the guard file is not needed).

## 2. Two pre-registered settings, selected on standard OOF macro-F1 only

| setting | weights | standard OOF macro-F1 | clean F1 @p=0.5 | clean F1 @p=0.7 | clean F1 @p=0.8 |
|---|---|---:|---:|---:|---:|
| **S1_balanced** (selected) | balanced | **0.3176** | 0.9444 (n=6,443; 25.8 %) | 0.8333 (n=2,536; 10.1 %) | 0.7222 (n=1,395; 5.6 %) |
| S2_uniform | none | 0.2980 | 0.9444 (n=10,003; 40.0 %) | 0.8333 (n=4,186; 16.7 %) | 0.6667 (n=2,755; 11.0 %) |

Selection rule was fixed before the run: **highest standard OOF macro-F1** → S1_balanced.
The clean-subset columns were read afterwards and played no part in the choice.

**The clean subset is diagnostic and optimistic.** It is the subset of ships the ensemble already
finds easy (models agree on the given label and are confident), so its macro-F1 (0.72–0.94) is a
*ceiling-looking* number, not a generalisation estimate. It must never be used to select, tune or
train; standard OOF macro-F1 (0.3176) is the only selection metric in this harness.

## 3. Per-class OOF performance (selected setting, all 25,000 train ships)

| label | support | precision | recall | F1 |
|---|---:|---:|---:|---:|
| purse_seining | 1723 | 0.6337 | 0.8323 | **0.7195** |
| trawling | 3466 | 0.7385 | 0.5736 | 0.6457 |
| cargo_transit | 4441 | 0.5598 | 0.5922 | 0.5756 |
| at_anchor | 2837 | 0.5640 | 0.5791 | 0.5715 |
| tanker_transit | 3461 | 0.4497 | 0.4713 | 0.4602 |
| drifting_breakdown | 757 | 0.3219 | 0.3461 | 0.3335 |
| fuel_transfer | 634 | 0.3356 | 0.3076 | 0.3210 |
| rendezvous_wait | 1009 | 0.3210 | 0.3003 | 0.3103 |
| sanctions_tanker | 438 | 0.3959 | 0.2215 | 0.2840 |
| longlining | 2086 | 0.2781 | 0.2267 | 0.2498 |
| catch_transshipment | 595 | 0.2362 | 0.2454 | 0.2407 |
| gps_spoofing | 459 | 0.2678 | 0.2135 | 0.2376 |
| going_dark | 579 | 0.1779 | 0.2228 | 0.1979 |
| mpa_fishing | 542 | 0.1534 | 0.1956 | 0.1719 |
| unlicensed_fishing | 708 | 0.1176 | 0.1992 | 0.1479 |
| research_survey | 1090 | 0.1315 | 0.1092 | 0.1193 |
| rescue_assist | 97 | 0.3529 | 0.0619 | 0.1053 |
| identity_swap | 78 | 1.0000 | 0.0128 | 0.0253 |
| **macro** | 25,000 | — | — | **0.3176** |

Structure: the four high-support, behaviour-distinct classes carry the score; the rare and
pair-defined classes (`identity_swap` 78, `rescue_assist` 97) are essentially unlearned —
`identity_swap` gets 1 of 78 right, which is what a threshold-free argmax does with 78 samples and
no pairwise reasoner (E3 keeps pair labels out of this harness entirely). This is the *expected*
behaviour of a weak baseline and is exactly why the harness reports macro-F1 rather than accuracy.

## 4. Noise estimate (confident-learning style, diagnostic)

Per-class joint of given vs predicted (`work/reports/c3_noise_estimate.csv`), selected setting:

| given | n | off-diagonal | est. error rate | dominant confusion |
|---|---:|---:|---:|---|
| purse_seining | 1723 | 289 | **0.168** | longlining (247) |
| cargo_transit | 4441 | 1811 | 0.408 | tanker_transit (1587) |
| at_anchor | 2837 | 1194 | 0.421 | rendezvous_wait (596) |
| trawling | 3466 | 1478 | 0.426 | longlining (332) |
| tanker_transit | 3461 | 1830 | 0.529 | cargo_transit (1608) |
| drifting_breakdown | 757 | 495 | 0.654 | at_anchor (377) |
| fuel_transfer | 634 | 439 | 0.692 | at_anchor (308) |
| rendezvous_wait | 1009 | 706 | 0.700 | at_anchor (522) |
| catch_transshipment | 595 | 449 | 0.755 | longlining (103) |
| longlining | 2086 | 1613 | 0.773 | purse_seining (652) |
| going_dark | 579 | 450 | 0.777 | unlicensed_fishing (113) |
| sanctions_tanker | 438 | 341 | 0.779 | cargo_transit (239) |
| gps_spoofing | 459 | 361 | 0.787 | tanker_transit (229) |
| unlicensed_fishing | 708 | 567 | 0.801 | longlining (148) |
| mpa_fishing | 542 | 436 | 0.804 | unlicensed_fishing (106) |
| research_survey | 1090 | 971 | 0.891 | trawling (388) |
| rescue_assist | 97 | 91 | 0.938 | drifting_breakdown (51) |
| identity_swap | 78 | 77 | 0.987 | tanker_transit (27) |

Pooled off-diagonal share = **0.5439 (13,598 / 25,000)**.

**Read this carefully — it is an upper bound, not a mislabel rate.** It is dominated by *model
error* at macro-F1 0.3176, not by label noise; a better model shrinks it toward the true noise
level. The task brief states label noise is ~10 %, and nothing here estimates that: our models are
too weak to separate "model is wrong" from "label is wrong". The one band where model error is
smallest — **unanimous models and p ≥ 0.90** (n = 825, 3.3 % of ships) — has a conflict share of
**0.0909**, which is the only number in this report that is plausibly of the same order as the
stated noise level, and even that is still contaminated.

`work/reports/c3_likely_mislabels.csv` (**DIAGNOSTIC-ONLY**, 13,598 rows, train ships only,
columns `ship_id, given_label, predicted_label, confidence, models_giving_given_label,
models_agreeing_with_prediction, note`) is sorted by confidence. 656 rows are conflicts at
confidence ≥ 0.7; 5,014 are conflicts where all three models agree with the *prediction*.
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
a52cb9d069ca7300119fdce70a7dfb64  work/reports/c3_metrics.csv
70054a38610f29c7afbf96cf551bafd8  work/reports/c3_per_class.csv
d8c3cfc6d202ca23357480da7a21b255  work/reports/c3_noise_estimate.csv
4bd72fc87e000dc4c97a7598d26a7a90  work/reports/c3_likely_mislabels.csv
ebc054ca6314548d2e9c4440127a92f1  work/reports/c3_output.txt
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

## 10. Files changed

- `work/scripts/c3_noisy_eval.py` — new harness.
- `work/reports/C3_report.md` — this report.
- `work/reports/c3_output.txt`, `c3_metrics.csv`, `c3_per_class.csv`,
  `c3_noise_estimate.csv`, `c3_likely_mislabels.csv` (DIAGNOSTIC-ONLY) — new outputs.
- `work/scripts/c2_adversarial_validation.py` — `frac_in_mpa` removed from `ALREADY_RELATIVE`.
- `work/audit/E10_waivers.md` — **W-C3-1** recorded.
- `work/INDEX.md` — C3 rows.
- `.gitignore` — whitelists the four C3 CSVs (they are `*.csv` and otherwise ignored).

## 11. What is left

- The harness is in place; the next modelling workstream should plug better models into the same
  gate (C2 manifest + C1 folds) and report the same two numbers side by side.
- **Do not** treat the clean-subset F1 (0.72–0.94) as an expected leaderboard score, and **do not**
  train on `c3_likely_mislabels.csv`: with a 0.3176 macro-F1 model, most of those "conflicts" are
  model errors, not mislabels.
- A trustworthy label-noise estimate needs a materially better model than this baseline; until
  then the only defensible statement is the unanimous-and-confident conflict share (0.0909 on 3.3 %
  of ships), and even that is contaminated.
