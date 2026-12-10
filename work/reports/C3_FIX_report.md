# C3-FIX — single seed, categorical parity, regenerated OOF metrics

Task: `task_0688b7da3335` / dispatch `ctx_2cfa047862b7`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (python 3.12.13, pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1,
lightgbm 4.7.0, xgboost 3.4.1). Seed **20261210** everywhere — including every ensemble member.
Status: **succeeded**.

> **LABEL DISCIPLINE (unchanged, E10 W-C3-1):** labels remain **TRAIN-only** targets and evaluation
> references. No label-derived feature, prior or threshold; the clean subset is still
> **diagnostic-only** and selection is still made on **standard OOF macro-F1** alone. No
> unlabelled/test labels, no `sample_submission.csv` values, no leaderboard, no external data, no
> token, no submission. No data file modified (MD5s in §4).

---

## 1. Defects found in C3 (commit `6b4c5ee`) and their fixes

### W1 — second ensemble member used `SEED + 1`

`work/scripts/c3_noisy_eval.py` line ~243 passed `SEED + 1` (20261211) to the second LightGBM
member. That breaks the binding single-project-seed policy, and the report's "SEED=20261210
everywhere" claim was therefore false.

**Fix.** Every member now receives `SEED` = 20261210. Diversity is a hyper-parameter property:

| member | lr | leaves | feature_fraction | subsample | min_child | max_bin |
|---|---:|---:|---:|---:|---:|---:|
| LightGBM A | 0.10 | 15 | 0.8 | 0.9 | 20 | 255 |
| LightGBM B | 0.07 | 31 | 0.6 | 0.7 | 40 | 63 |
| XGBoost | 0.10 | depth 4 | colsample 0.8 | 0.9 | — | — |

`fit_lgb` now takes the tunables explicitly, so the seed is a constant while the members stay
genuinely different learners/regularisations. The report's seed claim is corrected in place.

### N1 — XGBoost silently dropped the two categorical codes

The XGBoost member was fitted on `Xtr.drop(columns=cats)`, i.e. **34 of 36** features, while the
two LightGBM members used all 36 — the members were not comparable.

**Fix (encode, not disclose).** `fit_xgb` now takes the same frame with `flag_code` /
`vessel_type_code` as **`category` dtype** and sets `enable_categorical=True`
(`max_cat_to_onehot=32`). All three members consume **all 36 features**; nothing is dropped and no
one-hot expansion is needed (native categorical splits).

### Item 3 — clean-subset discipline

Unchanged and re-verified: `best = max(settings, key=lambda s: macro_f1(y, s["pred"], labels))`
selects on **standard OOF macro-F1 only**; the clean-subset thresholds (0.5 / 0.7 / 0.8) are
constants fixed at the top of the file and are only ever read into printed/reported columns.

---

## 2. Regenerated results (selected setting = S1_balanced, chosen on standard OOF only)

| setting | standard OOF macro-F1 | clean @p=0.5 | clean @p=0.7 | clean @p=0.8 |
|---|---:|---|---|---|
| **S1_balanced** (selected) | **0.3160** | 0.9444 (n=6,501; 26.0 %) | 0.8333 (n=2,515; 10.1 %) | 0.6111 (n=1,375; 5.5 %) |
| S2_uniform | 0.2968 | 0.9444 (n=9,989; 40.0 %) | 0.8333 (n=4,270; 17.1 %) | 0.6111 (n=2,720; 10.9 %) |

Before → after (both settings measured the same way): S1 **0.3176 → 0.3160**, S2 **0.2980 → 0.2968**.
The ranking is unchanged. The movement is **attributable to the two protocol fixes themselves**, not
to sampling: the second LightGBM member now draws its randomness from the project seed instead of
20261211, and XGBoost now sees the two categorical codes it was previously denying itself, so the
ensemble members changed and the OOF probabilities changed with them. (A pure re-seed of a *fixed*
member set would move the number similarly, but here the members genuinely differ — the fix is the
cause, and the point of the fix is protocol correctness rather than a score movement.)

One subset number moved more than the rest: clean macro-F1 at p ≥ 0.8 fell **0.7222 → 0.6111**.
That band is the smallest subset (n = 1,375 / 25,000 = 5.5 %) and the most brittle — its macro-F1
is a mean over 18 classes, so a single class flipping from F1 = 1.0 to F1 = 0.0 moves it by 1/18 =
0.0556, and losing two classes' worth of confident hits moves it by ~0.11. Read the p = 0.8 column
as a **small-subset diagnostic with ~1/18 quantisation**, not as a stable measurement; the p = 0.5
and p = 0.7 columns (n = 6,501 and 2,515) are the ones worth comparing across settings.

Per-class (selected): best `purse_seining` 0.7186, `trawling` 0.6425, `at_anchor` 0.5681,
`cargo_transit` 0.5668; worst `identity_swap` 0.0250 (1/78), `rescue_assist` 0.0870 (recall 0.0515 on 97).

Noise estimate: pooled off-diagonal **0.5470 (13,674 / 25,000)** — still an upper bound dominated
by model error, not a mislabel rate. The only near-plausible figure remains the
unanimous-and-p≥0.90 band: **0.0880 conflict share on n = 773 (3.1 %)**.
`c3_likely_mislabels.csv` now holds **13,674** rows (643 at confidence ≥ 0.7; 4,961 where all three
models agree with the disagreement) — still **DIAGNOSTIC-ONLY** and never a training set.

---

## 3. Determinism

Two consecutive runs of `c3_noisy_eval.py` after the fix are byte-identical (`md5sum` + `cmp`):

```
0fb5cc6438b793478109d4eca723e294  work/reports/c3_metrics.csv
929e47682bc8c27ffdf52f5755ca1040  work/reports/c3_per_class.csv
52603cc72017f4095296d61b83706d3e  work/reports/c3_noise_estimate.csv
2a08d9065cfee6545a7d08867151281e  work/reports/c3_likely_mislabels.csv
ea360b0e5cc888e71d2245d7848702e4  work/reports/c3_output.txt
```

Seed uniformity is now mechanical: `grep -n "SEED" work/scripts/c3_noisy_eval.py` shows the only
occurrences are the `SEED = 20261210` constant and `random_state=SEED` uses.

---

## 4. Data integrity

All MD5s match the A1 baseline; nothing was written to a data file:

```
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
35c12ee6449dc2ef4565099bb87d2e03  train_labels.csv  (read-only; never written)
```

---

## 5. E1–E10 audit (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | unchanged | features come from the C2 matrix; no side-table value added |
| E2 nested cross-fitting | unchanged | outer folds = C1 primary; in-fold weights; per-fold/per-sea relativisation |
| E3 pair-label discipline | unchanged | no pair labels or partner features |
| E4 reproducibility | **re-verified** | two runs byte-identical (§3) |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 / E7 | inherited | sentinel masking and dedup-aware counts unchanged |
| E8 balanced weights | unchanged | in-fold balanced weights; uniform contrast is S2 |
| E9 no sample_submission/LB | **honoured** | never read |
| E10 audit log | **this table + W-C3-1** | labels still TRAIN-only target/evaluation |

---

## 6. Files changed

- `work/scripts/c3_noisy_eval.py` — `SEED+1` removed (all members at `SEED`), hyper-parameter
  diversity made explicit, XGBoost now takes all 36 features via `enable_categorical=True`.
- `work/reports/C3_report.md` — seed claim corrected, ensemble description, regenerated metrics /
  per-class / noise tables, new caveats 7–8, new MD5s, top-of-file C3-FIX note.
- `work/reports/c3_metrics.csv`, `c3_per_class.csv`, `c3_noise_estimate.csv`,
  `c3_likely_mislabels.csv`, `c3_output.txt` — regenerated.
- `work/reports/C3_FIX_report.md` — this report.
- `work/INDEX.md` — C3-FIX rows.

## 7. What is left

Nothing on the C3 harness. The protocol is now seed-clean and feature-parity-clean; the modelling
workstream can plug stronger learners into the same gate (C2 manifest + C1 folds) and report
standard OOF and clean-subset macro-F1 side by side, with selection still on standard OOF only.
