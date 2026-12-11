# BASE — first validated tabular baseline and submission (Section 4)

**Task** `task_85d62ef180e8` · **Dispatch** `ctx_bdabfcf5bbd2` · **Spec** `work/specs/BASE_spec.md`
**Seed** `20261210` everywhere · **Folds** C1 primary (`work/reports/c1_folds_primary.csv`), no random split.

Status: **succeeded**.

---

## 1. Headline

| quantity | value |
|---|---|
| features used | **108** = **53 KEEP** (as-is, and this 53 *includes* the 2 categorical codes `vessel_type_code`, `flag_code`) + **55 RELATIVISE** (per-fold quantile only) |
| DROP features used | **0 of 7** — `sog_slow_share, draught_std, has_imo, owner_fleet_size, current_speed_mean, wave_mean, wind_mean` exist only as raw diagnostics in `fe1_raw_components.parquet` and are asserted out of the trained matrix at run time (hard set-intersection guard) |
| fold scheme | 5-fold C1 primary SGKF, folds 0–4 × 5,000 ships |
| **standard OOF macro-F1 (selected)** | **0.3379** (ensemble of 2 × LightGBM + 1 × XGBoost) |
| OOF top-1 accuracy | 0.4773 |
| best single member | LightGBM-A 0.3294 |
| submission | `outputs/submission.csv`, 15,000 rows, 18 spellings, C3-comparable clean-subset diagnostic |

The selected model is the **3-member ensemble** because it wins on **standard OOF macro-F1 only**
(0.3379 vs 0.3294 / 0.3269 / 0.3107). No threshold tuning, no per-class multipliers, no class-prior
correction — argmax only, as specified for this task.

## 2. Feature contract (E1/E2/E6/E7 honoured by construction)

* **KEEP (53)** come straight from `work/features/fe1_base.parquet` (production matrix).
* **RELATIVISE (55)** never enter as raw values. Inside every fold they are rebuilt by
  `fe1_featurize.fold_relativise()`: AS statistics fitted on that fold's **training ships only**,
  BB statistics from the **label-free** unlabelled+test pool, output mapped into `[0, 1]`.
  The final model uses the same function with all 25,000 train ships as the AS reference.
* **DROP (7)** are never selected: `fe1_base.parquet` does not carry them, and the script now
  asserts the hard set intersection `set(DROP) ∩ trained_columns == ∅` plus
  `len(trained) == 53 + 55` on every run. They survive in `fe1_raw_components.parquet` as **raw
  diagnostics only** (they are computed so the C2 decision can be reproduced), never as inputs.
* `vessel_type_code` and `flag_code` are passed as pandas `category` with one shared dictionary
  (integer codes, because XGBoost rejects float category indices).
* Owner-guarded ships already carry NaN owner aggregates plus `owner_feat_available = 0`; the flag
  is kept as a feature and **nothing is imputed** (LightGBM/XGBoost handle NaN natively).
* NaN in the four dynamic licence shares (134 ships, waiver W-FE1-4) stays NaN — "undefined", not
  zero, so the models are free to split on missingness.

## 3. OOF metrics (standard = the only selection criterion)

```
   model  oof_macro_f1  oof_accuracy     n  clean_f1_p50  clean_n_p50  clean_frac_p50  clean_f1_p70  clean_n_p70  clean_frac_p70  clean_f1_p80  clean_n_p80  clean_frac_p80
   lgb_a        0.3294        0.4659 25000           1.0         8537          0.3415        1.0000         4448          0.1779        0.9444         2896          0.1158
   lgb_b        0.3269        0.4774 25000           1.0         9096          0.3638        0.9444         5451          0.2180        0.8889         3636          0.1454
     xgb        0.3107        0.4193 25000           1.0         5520          0.2208        1.0000         2349          0.0940        0.8889         1420          0.0568
ensemble        0.3379        0.4773 25000           1.0         8239          0.3296        1.0000         3400          0.1360        0.8333         2140          0.0856
```

Per-fold accuracy is flat (0.475 · 0.477 · 0.486 · 0.467 · 0.482), so no fold is carrying the score.

**Clean-subset diagnostic (C3-comparable definition: agreement ≥ 2/3 **and** p(given) ≥ thr;
wider interval band for p(given).** It is reported because the C3 harness uses it, and it
**saturates** on this data: no incorrect OOF prediction anywhere has `p(given) ≥ 0.5`
(max `p(given)` over all 13,067 errors = 0.4936), so the p≥0.50 and p≥0.70 rows read 1.0000.
That is a property of the label noise, not evidence of a great model — which is exactly why C3
pre-registered it as diagnostic-only and why it was **not** used for selection.

**Confidence calibration (max-probability), the informative view:**

```
      bin    n   frac  mean_max_prob  accuracy
[0.0,0.2)  224 0.0090         0.1899    0.1562
[0.2,0.3) 3270 0.1308         0.2526    0.1869
[0.3,0.4) 2523 0.1009         0.3505    0.2755
[0.4,0.5) 5032 0.2013         0.4563    0.4398
[0.5,0.6) 5840 0.2336         0.5472    0.5082
[0.6,0.7) 3598 0.1439         0.6446    0.5589
[0.7,0.8) 1955 0.0782         0.7455    0.6445
[0.8,0.9) 1298 0.0519         0.8475    0.7874
[0.9,1.0] 1260 0.0504         0.9521    0.8873
```

Well ordered: 88.7 % accurate at max-prob ≥ 0.9, 18.7 % at 0.2–0.3. The model knows what it knows;
what it does not know is the noisy middle, which is the material for Section 5.

## 4. Per-class metrics (OOF, ensemble)

```
              class    n  precision  recall     f1
          at_anchor 2837     0.5650  0.6986 0.6247
      cargo_transit 4441     0.5486  0.6125 0.5788
catch_transshipment  595     0.3034  0.2387 0.2672
 drifting_breakdown  757     0.3625  0.2959 0.3258
      fuel_transfer  634     0.4239  0.2681 0.3285
         going_dark  579     0.3253  0.2107 0.2558
       gps_spoofing  459     0.5421  0.2244 0.3174
      identity_swap   78     1.0000  0.0256 0.0500
         longlining 2086     0.2593  0.2800 0.2692
        mpa_fishing  542     0.1948  0.1661 0.1793
      purse_seining 1723     0.6414  0.8044 0.7137
    rendezvous_wait 1009     0.3426  0.2448 0.2855
      rescue_assist   97     0.4000  0.1031 0.1639
    research_survey 1090     0.1430  0.1128 0.1262
   sanctions_tanker  438     0.5082  0.2123 0.2995
     tanker_transit 3461     0.4445  0.4629 0.4535
           trawling 3466     0.6451  0.6267 0.6357
 unlicensed_fishing  708     0.1905  0.2274 0.2073
```

Confusion matrix: `work/reports/baseline_confusion.csv` (18 × 18, rows = true).

**Where the model loses macro-F1.** The single biggest sink is the `at_anchor` column: 3,508 of
25,000 predictions (14 %) land there, of which 1,982 are correct and the rest are
`rendezvous_wait` (631 of 1,009), `drifting_breakdown` (451 of 757) and `fuel_transfer` (365 of
634) — three classes that are *defined by motion they do not have*, so per-ship aggregates cannot
separate them from a genuinely anchored vessel. The rare classes are the macro-F1 floor for a
different reason: `research_survey` (F1 0.126) is scattered into `trawling` 481 / `longlining` 248,
`identity_swap` (F1 0.050, recall 2.6 % on 78 ships) is split across `tanker_transit` 26 /
`cargo_transit` 22, and `rescue_assist` (F1 0.164) looks like `drifting_breakdown` 49 times out of
97. With 78–1,090 examples per class and no sequence model, that is the honest ceiling of an
aggregate-tabular baseline — and it names the Section 5 agenda precisely: per-class binary
detectors and thresholds for the rare classes, and the Group 6 encounter graph for the
`at_anchor` / `rendezvous_wait` / `identity_swap` confusions.

## 5. Fold audit (E2/E3)

* Folds consumed verbatim from `work/reports/c1_folds_primary.csv` — 5 × 5,000, no reshuffling,
  no random split, no leakage of a ship into its own training set.
* Every OOF prediction comes from a model that never saw that ship's fold (fold loop prints
  `n_train=20,000 n_val=5,000` for folds 0–4).
* `fold_relativise()` re-fits the AS quantile reference inside each fold, so the relativisation is
  itself cross-fitted; BB reference is label-free (unlabelled + test pool) and identical across folds.
* Encounter-pair grouping (E3) is a Group 6 artefact and is **not** used here; the C1 primary folds
  are ship-level SGKF. No pair labels, no partner labels, no reciprocity features.

## 6. Submission

`outputs/submission.csv` — **tracked in git** (the `.gitignore` exception `!outputs/submission.csv`
applies; every other file under `outputs/` stays ignored).

```
[PASS] submission row count = 15000 (expected 15,000)
[PASS] columns = ['id', 'label'] (expected id,label)
[PASS] submission ids unique
[PASS] submission ids == sample_submission ids
[PASS] submission id ORDER matches sample_submission
[PASS] labels within the 18 allowed spellings
[PASS] no NaN in submission
[PASS] all labels are strings
[PASS] OOF covers all 25,000 train ships
[PASS] every fold produced OOF rows
[PASS] test probabilities sum to 1
[PASS] OOF probabilities sum to 1
```

`sample_submission.csv` was read with `usecols=['id']` **only** — its placeholder labels were never
loaded. Predicted label distribution: trawling 2,527 · tanker_transit 2,030 · cargo_transit 2,012 ·
at_anchor 1,854 · purse_seining 1,343 · longlining 1,311 · drifting_breakdown 772 ·
research_survey 697 · going_dark 586 · catch_transshipment 423 · unlicensed_fishing 341 ·
rendezvous_wait 317 · sanctions_tanker 233 · mpa_fishing 214 · fuel_transfer 175 · gps_spoofing 121 ·
identity_swap 23 · rescue_assist 21.

## 7. Artefacts and determinism

| artifact | content |
|---|---|
| `work/scripts/baseline_model.py` | the whole pipeline (≤ 300 lines, no label-derived anything) |
| `work/reports/baseline_oof_probs.parquet` | 25,000 × 22 = `ship_id, fold, y, pred` + 18 class probabilities — **not tracked** (regenerable from the script in ~4 min) |
| `work/reports/baseline_test_probs.parquet` | 15,000 × 20 = `ship_id, pred` + 18 class probabilities — **not tracked** (regenerable) |
| `work/reports/baseline_metrics.csv`, `baseline_per_class.csv`, `baseline_confusion.csv`, `baseline_calibration.csv` | **tracked** (explicit `.gitignore` exceptions) — small, human-readable evaluation detail computed on **TRAIN labels only** |
| `work/reports/baseline_output.txt` | **tracked** — deterministic full log |
| `outputs/submission.csv` | **tracked** — the deliverable (`.gitignore` exception `!outputs/submission.csv`) |

Tracking policy in one line: the **submission and all four metric CSVs are tracked** (committed
here, not merely described); the two probability parquets stay gitignored because `*.parquet` is
excluded repo-wide and both are byte-reproducible from the committed script in ~4 minutes. The
same policy is mirrored in `work/INDEX.md`.

Two consecutive runs are **byte-identical**:

```
d8c18c0871b1757543e84cfae7fb0f25  work/reports/baseline_oof_probs.parquet
b777de0cf92384bfbfac412789304349  work/reports/baseline_test_probs.parquet
d834e9fcddac2fb8329e7f4414659558  outputs/submission.csv
c65b5ec4117177a93ae8a8cbeb6bf60a  work/reports/baseline_metrics.csv
eda55eca662876666695ce1c9f92c4d4  work/reports/baseline_per_class.csv
cd02e0190dc820b1c68bb6551b985e84  work/reports/baseline_calibration.csv
```

(Both runs used `deterministic=True, force_row_wise=True, num_threads=4` for LightGBM and
`tree_method=hist, n_jobs=4` for XGBoost, with `SEED=20261210` for every member; `cmp` on the two
full logs is identical.)

Data MD5s unchanged from the A1 baseline: `train_pings 92158e8c…` · `unlabelled_pings 324587a9…` ·
`test_pings c984c15e…` · `train_labels 35c12ee6…`.

## 8. FE1 text nits folded in (spec item 7)

1. `work/INDEX.md` headline and `FE1_FIX_report.md` §1/§4 header: `24.5 %` → **`24.0 %`**.
2. `FE1_FIX_report.md` §4 preamble reworded: it no longer claims to show "as it stood at
   `4a38ec4`"; it states that the block shows **current** values and names the three superseded
   figures (27,626 / 1,664 / 82.1 % / 24.3 %) explicitly.
3. New direct assertion in `work/scripts/fe1_featurize.py`:

```
[PASS] total ships with any NaN dynamic licence share = 134 (126 all-off-grid-licence + 8 with no in-grid ping)
[PASS] the four dynamic licence columns are NaN on exactly the same 134 rows
```

FE1 still passes all **37** checks, and its three artefacts are unchanged
(`4374f2a8` / `075ef5b5` / `b7712647`).

## 9. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of joins | **inherited, unchanged** | all features come from FE1, which enforces as-of; this script adds no side-table join |
| **E2** nested cross-fitting | **applied** | C1 primary folds consumed verbatim; `fold_relativise()` re-fitted per fold; final model refit on all train; no public-leaderboard signal |
| **E3** pair-label discipline | **n/a here** | no pair/encounter features in this baseline; carrier exists for Group 6 |
| **E4** reproducibility | **honoured** | repo pinned, uv.lock committed, two runs byte-identical |
| **E5** Kaggle privacy | **honoured** | no token, no upload, no external data, no pretrained AIS weights |
| **E6** sentinel masking | **inherited** | 511 / −128 / 15 nulled inside FE1 before kinematics |
| **E7** duplicate handling | **inherited** | dedup-aware rates in FE1; dt/gap caveat recorded as W-FE1-3 |
| **E8** balanced weights | **applied** | class-balanced sample weights per training fold; **no** per-class thresholds or multipliers in this task |
| **E9** no sample_submission/LB signal | **honoured** | `usecols=['id']` only; 15,000 rows; 18 spellings; validated |
| **E10** audit + waivers | **recorded** | W-FE1-1…W-FE1-4 in `work/audit/E10_waivers.md`; label use limited to TRAIN supervision |

**Labels**: `train_labels.csv` is the supervised target and the evaluation reference for TRAIN ships
only. It is not a feature, not a prior, not a threshold, and the clean subset never influenced
selection.

## 10. What is next (Section 5)

1. Per-class thresholds / multipliers, fitted **inside** the folds (never on OOF-then-refit), which
   is where the `at_anchor` collapse and the rare-class floor can actually be bought back.
2. Binary detectors for the rarest classes (`identity_swap`, `rescue_assist`, `sanctions_tanker`,
   `mpa_fishing`) instead of one 18-way softmax.
3. Group 6 encounter graph for `identity_swap` / `rendezvous_wait` / `catch_transshipment`, which
   are currently absorbed into `at_anchor`.
