# C2 — Label-free adversarial validation and the feature-pruning manifest

Task: `task_0da520e2b31b` / dispatch `ctx_40c083e01cdc`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (python 3.12.13, pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1,
lightgbm 4.7.0, duckdb 2.0.1, shapely 2.2.0)
Seed: **20261210** everywhere (splits, LightGBM, permutation sampling). Never 42 / 0.
Status: **succeeded**.

> ## ✅ LABEL-FREE
> **This task never opened `train_labels.csv`.** No label statistic, no label-derived feature,
> prior, threshold, pseudo-label or model input was produced. `sample_submission.csv` (which
> looks like the row set) was **not** read for this report. No leaderboard, no external data, no
> Kaggle token, no submission. The domain discriminator (AS = 0, BB = 1) is **DIAGNOSTIC ONLY**
> and must never become a production feature or a prediction.

Script: `work/scripts/c2_adversarial_validation.py`
Raw log: `work/reports/c2_adversarial_output.txt`
Manifest: `work/reports/c2_feature_manifest.csv` (51 candidate rows)
Candidate matrix (cache): `work/reports/c2_candidate_matrix.parquet` (65,000 × 55, gitignored)

---

## 1. Headline findings

1. **Raw candidates separate the seas perfectly** — full candidate set, 5-fold adversarial
   **AUC = 1.0000 ± 0.0000**. Driver #1 is `track_month` (gain share 87.6 % — AS is Jun–Aug,
   BB is Oct–Nov), #2 `nearest_port_id` (raw per-sea vocabulary, 11.2 %), #3 `lon_mean`.
2. **Dropping every mandated leak is necessary but nowhere near sufficient** — after removing
   raw lat/lon, raw port/sector/zone ids, raw weather and calendar month/day the geography-blind
   discriminator still reaches **AUC = 0.9999 ± 0.0000** (run B). This reproduces B3's
   `0.9996 ± 0.0001`, the number it has to be reconciled with (§5).
3. **Per-feature relativisation does not fix it** — replacing every absolute-scale candidate by
   its per-sea z-score (run C) or per-sea quantile rank (runs E/G, exact marginal equalisation)
   leaves **residual AUC = 1.0000 ± 0.0000**. Cause, diagnosed in §4: the AS↔BB difference is
   *multivariate* (joint distribution), plus a handful of point-mass/discrete fields that no
   monotone transform can equalise.
4. **The irreducible floor is high** — the 12 `KEEP` (already scale-free) candidates alone still
   give **0.8004 ± 0.0026**; a *five*-feature rank-relativised set (gap share, length, depth,
   shore distance, speed) still gives **0.9834 ± 0.0004**; the best 2-feature depth-3 tree reaches
   **0.8537**. Single features are all ≈ 0.50 after ranking.
5. **Sanity contrast passes** — unlabelled vs test (both BB, pruned+relativised set)
   **AUC = 0.5027 ± 0.0043**, i.e. ≈ chance, so the 1.000/0.9999 figures are a genuine AS↔BB
   difference rather than a split artefact.
6. **Owner identity does not inflate separability** — GroupKFold(5) by `owner_id` gives
   1.0000 on the full set and 1.0000 on the manifest set, identical to the stratified split, so
   the shift is not an owner-level artefact. `owner_fleet_size` is dropped anyway (E2 owner
   guard).
7. **Conclusion for the project:** pruning removes the *transparent* leaks and is still
   mandatory, but the sea shift cannot be closed by feature surgery. The mitigation is
   validation design (C1's OOD folds) plus domain adaptation / BB-side training — not more
   pruning. Recorded as an explicit warning on the manifest itself.

---

## 2. Candidate matrix (all 65,000 ships, probe-style, diagnostic only)

Built with DuckDB over the three ping files (4,538,039 / 3,171,783 / 1,898,423 pings):

* **E6 sentinels masked** before any kinematic use (`heading=511`, `rot=-128`,
  `nav_status=15` are carried only as raw *shares* `heading511_share` / `nav15_share`).
* **E7 duplicates**: `n_raw`, `n_dedup`, `dup_share` and `ping_rate_per_h = n_dedup /
  track_hours` — the rate uses the deduplicated count, the raw count is never a rate.
* **E1 as-of `port_calls`**: only calls with `departure < track_start` (tz-naive UTC compare).
  Kept 31,194/37,555 (train), 33,341/37,304 (unlabelled), 20,130/22,602 (test) ship-call links;
  ships with ≥ 1 prior call: 16,878 / 25,000, 17,603 / 25,000, 10,697 / 15,000. Those links
  feed only `n_port_calls_asof`, `last_port_id_asof` (dropped) and
  `days_since_prior_port_call`. No licence or `registry_history` join is used in C2.
* **Spatial candidates**: point-in-polygon MPA containment on every ping (shapely
  `contains_xy` over the region's five polygons) → `frac_in_mpa`; boundary distance at the mean
  position → `dist_mpa_boundary_km`; haversine to all 14 ports → `nearest_port_id`,
  `dist_nearest_port_km`, `dist_nearest_anchorage_km`, `dist_nearest_commercial_km`; 2° sector
  grid arithmetic → dominant raw `sector_code`. Polygon/grid geometry is read only.
* **Static**: `vessels.csv` only (`length_m`, `gross_tonnage`, `year_built`, `has_imo`,
  `vessel_type_code`, `flag_code`, `owner_fleet_size`) plus per-ship draught/LoA stats.

**51 candidates**: 11 `raw`, 30 `relativised`, 10 `static`. All are *probe* aggregates — this
task writes **no production feature file** (see the E10 waiver W1 constraint).

---

## 3. Adversarial protocol and AUC ladder

Target = domain (train AS = 0, n = 25,000; unlabelled+test BB = 1, n = 40,000).
Primary CV = `StratifiedKFold(5, shuffle=True, random_state=20261210)` over 65,000 rows — one row
per ship, no cross-row group structure, so plain stratified folds are correct here
(`StratifiedGroupKFold` stays reserved for the E2/E3 behaviour models, as in B3).
Model = `LGBMClassifier(objective=binary, n_estimators=400, lr=0.05, num_leaves=31,
min_child_samples=20, feature_fraction=0.9, deterministic=True, force_row_wise=True,
num_threads=4, random_state/bagging_seed/feature_fraction_seed/data_random_seed=20261210)`.

| variant | mean AUC | sd | min | max |
|---|---:|---:|---:|---:|
| **A** full candidate set (51) | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| **A'** full set, owner-GroupKFold(5) | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **B** pruned: DROP removed, values still absolute (37) | **0.9999** | 0.0000 | 0.9999 | 1.0000 |
| **C** pruned + per-sea **z** | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **C'** pruned + per-sea z, owner-GroupKFold | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **E** pruned + per-sea **rank**, owner-GroupKFold | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **F** KEEP-only (RELATIVISE dropped), 12 | 0.8004 | 0.0026 | 0.7974 | 0.8045 |
| **G** final manifest set (KEEP + RELATIVISE = per-sea rank) | **1.0000** | 0.0000 | 1.0000 | 1.0000 |
| **G'** final manifest set, owner-GroupKFold | 1.0000 | 0.0000 | 1.0000 | 1.0000 |
| **H** minimal independent set (5 feats, per-sea rank) | 0.9834 | 0.0004 | 0.9829 | 0.9841 |
| **D** sanity: unlabelled vs test (both BB), pruned+relativised | 0.5027 | 0.0043 | 0.4963 | 0.5067 |

Importances (full detail in the raw log §4): mean **gain** over the five folds of run A —
`track_month` 622,205 (87.6 % of total gain), `nearest_port_id` 79,655 (11.2 %), `lon_mean` 8,367
(1.2 %), then `gap_gt1h_share`, `dshore_mean`, `sog_std`, `dist_mpa_boundary_km`, `dt_p90`,
`sog_mean`, `depth_std`. **Permutation** importance is measured on the non-saturated KEEP-only
model (run F) because permuting one feature of a saturated 1.0000 discriminator cannot change the
score; there the top drivers are `wave_anomaly_z` 0.165, `wind_anomaly_z` 0.153,
`cur_along_cog` 0.107, `cur_anomaly_z` 0.104, `dup_share` 0.036.

**Residual AUC after pruning + relativisation (the number this task exists to measure):
1.0000 ± 0.0000 — no measurable drop.** Per §4 this is a finding about the data, not a failure of
the transform.

---

## 4. Why the residual does not fall (diagnosis, as the spec requires)

Three distinct mechanisms, each measured:

**(a) Point-mass / discrete fields cannot be relativised by any monotone transform.**
`draught_std` is an exact zero for 99.2 % of AS ships and 98.7 % of BB ships, but the *non-zero*
share is 0.8 % vs 1.3 %; the zero block therefore lands at a different averaged rank in each sea,
and the feature separates the domains at **AUC 0.5024 → 0.0127 after per-sea ranking** (raw AUC →
rank AUC; the ranking makes it *more* separable, not less). Same mechanism: `has_imo`
(0.4789 → 0.7715), `sog_slow_share` (0.4956 → 0.7879), `n_port_calls_asof` (0.5230 → 0.3939),
`frac_in_mpa` (0.5100 → 0.1561). The manifest carries this evidence in
`residual_auc_after_per_sea_rank` and turns it into a **coarsen-into-buckets** instruction for the
affected `RELATIVISE` rows; `draught_std` and `sog_slow_share` are dropped outright.

**(b) The shift lives in the joint distribution, not in the marginals.** After ranking every
`RELATIVISE` feature within its sea (each marginal then *is* identical by construction), the single
-feature AUCs are all ≈ 0.50, yet: the best 2-feature depth-3 tree reaches **0.8537**
(`wind_anomaly_z + gap_gt1h_share` and many ties), a 5-feature set reaches **0.9834**, and the
37-feature set reaches **1.0000**. Interpretation: (i) AS/BB differ in *dependence* between
cadence, speed, depth, size and weather (different fleet mix, different reception geometry);
(ii) several candidates are *mutually determined* — `ping_rate_per_h = n_dedup / track_hours`,
`dt_med ≈ 3600·track_hours / n_dedup`, `dup_share = 1 − n_dedup/n_raw` — and after independent
per-feature transforms those identities stop being mutually consistent in a sea-specific way,
which is itself a fingerprint. A linear model on the ranked set gets only 0.567; the tree model
exploits exactly this structure. **Per-feature relativisation is therefore structurally
insufficient; only joint (density-ratio / domain-adaptive) methods or BB-side training can close
it.**

**(c) Non-eliminable residual by construction.** Run F (12 already-scale-free features:
anomaly z-scores, `dup_share`, `night_share`, `cur_along_cog`, `year_built`, `flag_code`,
`vessel_type_code`, …) still gives 0.8004, so even the "safe" list carries ~0.8 AUC of sea
information. Downstream workers must not read "KEEP" as "transferable".

---

## 5. Reconciliation with B3 (`0.9996 ± 0.0001`) — agreement, not contradiction

| quantity | A2 | B3 | C2 (this task) | why different |
|---|---|---|---|---|
| geography-blind AS/BB AUC | 0.932 | 0.9996 ± 0.0001 | **0.9999 ± 0.0000** (run B) | **Feature-set effect.** B3 used 46 labels-free ping aggregates (`n_raw`, `dt_med/p90/p99`, `gap_gt1h/6h`, `sog_*`, `depth_*`, `dshore_*`, `rssi_*`, `T_share`, sentinel shares, static size). C2 adds the **side-table and spatial block** B3 did not have: as-of `port_calls` counts/recency, MPA containment and boundary distance, distance to commercial/fishing ports and anchorages, `dist_mpa_boundary_km`, and a duplicate-aware `ping_rate_per_h`. A richer feature set can only add separability, hence 0.9999 ≥ 0.9996. A2's 0.932 is the low end because its aggregates were *ping-level pooled* (fewer cadence/GAP features, no side tables). |
| gap/cadence ranking | — | `gap_gt1h` KS 0.699, `dt_p99` 0.698, `dt_p90` 0.619 | `gap_gt1h_share` KS 0.6990, `dt_p90` 0.6187 | identical to three decimals — same physical finding, same aggregation |
| `n_dedup` / `n_raw` | present | KS 0.265 | KS 0.2648 / 0.2645 | same |
| `lon_mean` | — | KS 0.998 | KS 0.9984 | same |
| `draught_std` | — | KS 0.0048 (judged "stable, keep") | **dropped**: 99 % zeros, non-zero share 0.8 % AS vs 1.3 % BB (rank AUC 0.0127) | new evidence, not a contradiction — B3 only looked at the *marginal* shift, C2 checks rank-separability with ties |
| `nav15_share` | — | KS 0.113 → "relativise/mask" | not used as a candidate at all (sentinel unmasked-rate is itself a coverage artefact) | stricter application of B3's own recommendation |
| `vessel_type` / `flag` | — | categorical only | KEEP, categorical use only, `vessel_type_code` KS 0.0358 | consistent |

The two audits agree on the substance: **raw coordinates are the most obvious separator but the
behavioural/environmental/coverage aggregates themselves encode the sea.** C2's extra features
explain the small (0.0003) numeric gap; both numbers are the same statement measured on
overlapping-but-not-identical feature sets and on the same seeded 5-fold split family.

---

## 6. Manifest summary (`work/reports/c2_feature_manifest.csv`, 51 rows)

Columns: `feature, family, decision, adversarial_gain_importance, adversarial_gain_share,
adversarial_perm_importance, ks_as_vs_bb, residual_auc_after_per_sea_rank, as_mean, bb_mean,
relativised_counterpart, reason`.

| decision | n | members |
|---|---:|---|
| **DROP** | 14 | `lat_mean`, `lon_mean`, `nearest_port_id`, `sector_code`, `mpa_zone_id`, `last_port_id_asof`, `wind_mean`, `wave_mean`, `cur_mean`, `track_month`, `track_day`, `owner_fleet_size`, `draught_std`, `sog_slow_share` |
| **RELATIVISE** | 25 | `gap_gt1h_share`, `dt_med`, `dt_p90`, `n_raw`, `n_dedup`, `ping_rate_per_h`, `sog_mean`, `sog_std`, `sog_max`, `length_m`, `loa_mean`, `gross_tonnage`, `draught_mean`, `depth_mean`, `depth_std`, `depth_grad`, `dshore_mean`, `dshore_min`, `dshore_std`, `dist_nearest_port_km`, `dist_nearest_anchorage_km`, `dist_nearest_commercial_km`, `dist_mpa_boundary_km`, `frac_in_mpa`, `n_port_calls_asof` |
| **KEEP** | 12 | `track_hours`, `night_share`, `dup_share`, `cur_along_cog`, `cur_anomaly_z`, `wind_anomaly_z`, `wave_anomaly_z`, `days_since_prior_port_call`, `year_built`, `flag_code`, `vessel_type_code`, `has_imo` |

**Mandated drops are honoured exactly**: raw lat/lon, raw port/sector/zone ids, raw weather
(`wind_mean`, `wave_mean`, `cur_mean`), month/day. Each raw drop names its sea-relative
replacement in `relativised_counterpart` (`nearest_port_id → dist_nearest_port_km`,
`mpa_zone_id → frac_in_mpa, dist_mpa_boundary_km`, `wind_mean → wind_anomaly_z`, …); position and
calendar have **no** replacement and say so.

**Instructions attached to the decisions (binding on A3/A4/A5):**
1. `DROP` = never a model input, in any encoding (no one-hot of the raw ids either: they are
   per-sea vocabularies).
2. `RELATIVISE` = the raw value must **never** be fed. Use the per-sea quantile (rank or
   bucket), fitted **per fold** inside E2 — AS statistics from the fold's training ships only,
   BB statistics from unlabelled+test (label-free). For the point-mass rows, use coarse buckets,
   not a continuous transform.
3. `KEEP` = numeric as-is, but read §4(c): ~0.80 AUC of sea information is still present in this
   list alone. `KEEP` means "no additional pruning justified", **not** "domain-invariant".
4. `vessel_type_code` / `flag_code` are **categorical only** (global arbitrary codes, never
   ordinals), matching B3.
5. **The manifest cannot make the discriminator honest.** Any model must be validated on C1's
   OOD folds (leave-one-region-out, last-3-weeks temporal holdout) and must not rely on random
   AS splits, because BB is separable from AS at AUC ≈ 1 through the joint distribution.

---

## 7. E1–E10 audit

| gate | touched? | how |
|---|---|---|
| **E1 as-of** | **respected** | `port_calls` filtered to `departure < track_start` (tz-naive UTC compare, no call overlapping a track); 31,194/37,555 (train),
33,341/37,304 (unlabelled), 20,130/22,602 (test) ship-call links kept. No licence / `registry_history` / `destination` joins are used in C2 at all. Static `vessels.csv` fields are time-invariant → no as-of requirement. |
| **E2 nested cross-fitting** | **informed, not exercised** | no behaviour model. The manifest *requires* that every `RELATIVISE` transform be fitted per fold; the per-sea statistics used here are diagnostic-only and are not exported as features. |
| **E3 pair-label discipline** | n/a | no labels, no encounter graph. |
| **E4 reproducibility** | **met** | script committed, `.venv`/`uv.lock` untouched, two consecutive runs byte-identical (see §8), no data file modified (MD5s verified in-run against the A1 baseline, all `OK`). |
| **E5 Kaggle privacy** | honoured | no token, no upload, no external AIS data, no external dataset. |
| **E6 sentinel masking** | **applied** | `heading=511`, `rot=-128`, `nav_status=15` are nulled before any use; the only sentinel-derived candidates are raw *shares* (`heading511_share`, `nav15_share` are computed but **not** part of the 51 candidates — sentinel rates are coverage artefacts, per B3). |
| **E7 duplicate aggregation** | **applied** | `n_raw` vs `n_dedup`, `dup_share`, and `ping_rate_per_h = n_dedup / track_hours` (rate never uses raw counts). |
| **E8 uniform/balanced weights** | n/a-ish | the discriminator is a diagnostic; `scale_pos_weight` deliberately left at 1 (AUC is rank-based and insensitive), no per-class threshold is produced. |
| **E9 no sample_submission/LB signal** | **honoured** | `sample_submission.csv` neither read nor imported; no leaderboard feedback; no submission written. |
| **E10 audit log** | **this table** | `work/audit/E10_waivers.md` → new entry **W-C2-1** records that the adversarial model is diagnostic-only (extends W1), that no label file is read, and that the candidate matrix must not be imported as production features. |

**Label access:** none. `grep -rn "train_labels" work/scripts/c2_adversarial_validation.py` → no
match. **Waivers needed:** none (fully label-free); W-C2-1 is a recording of the diagnostic, not
a deviation.

---

## 8. Reproducibility

Two consecutive runs of `uv run work/scripts/c2_adversarial_validation.py` produce byte-identical
artefacts (checked with `md5sum` + `cmp` on stdout):

```
32125476f1ba43df44ec2965140353c7  work/reports/c2_feature_manifest.csv
200fa5ac7d37b36510bbc543c960f23e  work/reports/c2_adversarial_output.txt
884f5467e8cf6bb33529f714812cf0a0  work/reports/c2_candidate_matrix.parquet
```

Determinism controls: single-threaded DuckDB (`set threads = 1`), fixed row order
(`sort_values("ship_id", kind="mergesort")`), seeded `StratifiedKFold`/`GroupKFold`, LightGBM
`deterministic=True, force_row_wise=True, num_threads=4` with all four seeds pinned to 20261210,
seeded permutation subsampling, fixed float formatting, LF line endings, and no timestamps in any
output.

Data integrity (in-run, against the A1 baseline): `train_pings.parquet`, `unlabelled_pings.parquet`,
`test_pings.parquet`, `port_calls.csv`, `ports.csv`, `protected_zones.csv`, `sectors.csv`,
`vessels.csv` all `OK`. No `*.parquet` / `*.csv` was written to or modified.

---

## 9. Files changed

- `work/scripts/c2_adversarial_validation.py` — new (analysis + manifest generator).
- `work/reports/C2_report.md` — this report.
- `work/reports/c2_adversarial_output.txt` — raw log (KS table, rank-residual table, AUC ladder,
  importances, pairwise diagnosis).
- `work/reports/c2_feature_manifest.csv` — the machine-readable manifest (51 rows).
- `work/reports/c2_candidate_matrix.parquet` — cached 65,000-row candidate matrix (gitignored,
  regenerated deterministically).
- `work/INDEX.md` — C2 rows added.
- `work/audit/E10_waivers.md` — W-C2-1 recorded.
- `work/specs/C1_FINAL2_REVIEW_spec.md` — hard-coded old finish handle replaced by the
  "use the terminal handle from your dispatch/wake message" rule (Orca reassigns handles).
- `work/reports/C1_FINAL2_report.md` — "stray `-l` removed" claim corrected (the file was already
  absent; that commit only widened `.gitignore`).
- `.gitignore` — `!work/reports/c2_feature_manifest.csv` whitelist (it is `*.csv`, otherwise ignored).

## 10. What is left / recommended next steps

- **A3/A4/A5 must** consume the manifest: never feed a `DROP`, feed a `RELATIVISE` only as a
  per-fold per-sea quantile/bucket, treat `KEEP` as "not additionally pruned" (not as
  domain-invariant).
- **Do not** spend more effort on feature pruning to close the AS↔BB gap — §4 shows the ceiling.
  Spend it on (i) C1's OOD folds for every reported score, (ii) BB-side training / domain
  adaptation on the 40,000 unlabelled+test ships (CORAL/DANN or pseudo-labelling with
  label-free confidence), and (iii) per-sea calibration of predicted probabilities.
- The diagnostic discriminator and this matrix stay **out** of the production path (W1/W-C2-1).
