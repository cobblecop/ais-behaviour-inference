# B4 — Known pairwise-event verification (diagnostic)

**Script:** `work/scripts/b4_pair_events.py` (label-free encounter detector)
**Inputs:** `train_pings.parquet` (4,538,039 pings, 25,000 ships, AS) + `vessels.csv`
  + `train_labels.csv` (DIAGNOSTIC ONLY)
**Artifacts:**
- `work/reports/b4_output_full.txt` — run log (counts, P/R, coverage, percentiles, recipes)
- `work/reports/b4_episodes_full.csv` — per-episode table (gitignored as `*.csv` by repo policy; on disk)
- `work/reports/b4_identity_stitch_full.csv` / `.txt` — identity_swap diagnostic
**Mode:** diagnostics only. No behaviour model, no submission, no production features.

---

## What this verifies

Four task classes have a *pairwise* signature that per-ship motion features cannot
capture: `fuel_transfer`, `catch_transshipment`, `rescue_assist` (all co-location events)
and `identity_swap` (not co-location — a transponder discontinuity). This script builds a
**label-free** encounter detector, then (diagnostically) checks whether detected encounters
line up with the known TRAIN pairwise labels.

## 1. Detector design (label-free)

- Candidate generation: DuckDB self-join on `(floor(ts/600), floor(lon/0.05), floor(lat/0.05))`
  over pings with `sog ≤ 10 kn`; neighbouring grid cells (±1) and the same 10-min bucket.
- Exact haversine distance computed; candidate rows kept at `≤ 5 km`.
- Episodes: maximal runs of consecutive buckets (gap ≤ 1 bucket) per pair with
  `dist ≤ threshold`; duration `(last−first)·600 + 600 s`; kept if `duration ≥ 600 s`
  (min 10 min, i.e. ≥ 2 buckets).
- Thresholds: **5 / 1 / 0.5 / 0.2 km**; primary = **1 km**.
- Sentinels (`heading=511`, `rot=−128`, `nav_status=15`) excluded from kinematics (E6).

## 2. Episode counts by threshold (from `b4_output_full.txt`)

```
thr=5.0km episodes=17,899  pairs=11,151
thr=1.0km episodes= 2,011  pairs= 1,112
thr=0.5km episodes= 1,233  pairs=   426
thr=0.2km episodes=   952  pairs=   193
```

## 3. Ship-level coverage (strongest evidence the detector is label-aligned)

Fraction of each class appearing in ≥1 episode @1 km vs all-ship background:

| class | ships | in ≥1 episode | coverage | lift |
|---|---:|---:|---:|---:|
| fuel_transfer | 634 | 175 | 27.6 % | **3.34×** |
| catch_transshipment | 595 | 175 | 29.4 % | **3.56×** |
| rescue_assist | 97 | 23 | 23.7 % | **2.87×** |
| identity_swap | 78 | 7 | 9.0 % | 1.09× |
| (background, all ships) | 25,000 | 2,066 | 8.3 % | 1.00× |

The three co-location classes are 2.9–3.6× more likely than a random ship to sit in a
close encounter. `identity_swap` ≈ background (1.09×) — the correct negative result: it is
**not** a proximity event.

## 4. Pair precision / recall vs known same-class pairs @1 km (DIAGNOSTIC)

Universe = unordered pairs of same-class TRAIN ships whose AIS time windows actually
overlap (only those could ever meet). Recall is bounded by the fact that most labelled
ships meet *differently-labelled or unlabelled* partners.

| class | ships | possible overlap pairs | detected same-class pairs | all detected pairs | recall (overlap) |
|---|---:|---:|---:|---:|---:|
| fuel_transfer | 634 | 7,568 | 59 | 1,112 | 0.78 % |
| catch_transshipment | 595 | 7,335 | 50 | 1,112 | 0.68 % |
| rescue_assist | 97 | 181 | 5 | 1,112 | 2.76 % |
| identity_swap | 78 | 118 | 0 | 1,112 | 0 % |

Low same-class pair recall is **expected and not a detector failure** (see §8): a
`fuel_transfer` ship typically meets a partner that is unlabelled or carries a different
label, so it cannot appear as a "same-class pair". The **coverage lift in §3** is the
honest measure of detection quality.

## 5. Per-class metric percentiles (p10 / p50 / p90) @1 km

| class | n_pairs | min_dist p50 (km) | med_dist p50 (km) | duration p50 (s) | rel_sog p50 (kn) | shared_slow p50 (s) | draught_delta p50 (m) |
|---|---:|---:|---:|---:|---:|---:|---:|
| fuel_transfer | 59 | 0.035 | 0.049 | 1,200 | 0.15 | 1,200 | 1.0 |
| catch_transshipment | 50 | 0.038 | 0.054 | 1,800 | 0.15 | 1,800 | 1.0 |
| rescue_assist | 5 | 0.238 | 0.433 | 1,200 | 0.10 | 1,200 | 1.0 |

Notable: **rescue_assist** happens at a much **larger standoff** (`min_dist` p50 0.238 km
vs 0.035–0.038 km for fuel/catch) and has **near-perfect COG alignment**
(`mean_cog_align` p50 = 0.999, p10 = 0.998) — the tug holds station alongside the assisted
vessel. Draught delta p50 = 1.0 m for all three (coarse reporting) — a **weak** separator,
flagged for the modelling stage.

## 6. Partner vessel_type profile (matches doctrine)

| class | side-A top types | side-B top types | expected |
|---|---|---|---|
| fuel_transfer | bunker 120, tanker 47, cargo 45 | bunker 76, cargo 67, tanker 52, fishing 15 | bunker/tanker ↔ cargo/tanker ✓ |
| catch_transshipment | fishing 298, reefer 180, research 18 | reefer 265, fishing 205, bunker 17 | fishing ↔ reefer/cargo ✓ |
| rescue_assist | fishing 37, tug 10 | tug 37, fishing 10 | tug ↔ fishing/drifter ✓ |
| identity_swap | (no co-location episodes) | — | discontinuity, not proximity ✓ |

## 7. identity_swap — discontinuity, not proximity

For all 78 known `identity_swap` ships, take the largest spatial hop within 1h and test
whether a cross-track stitch to the nearest other vessel beats self-continuation:

- per-ship max-hop **p50 / p90 / p99 = 13.7 / 23.6 / 729.1 km** vs background **7.1 / 25.1** km
  (median hop ≈ 2× background).
- cross-track stitch **gain > 0** for **35.9 %** of known ships.
- "recovered" (gain>0 **and** cross-stitch ≤5 km) for **9.0 %**.

A pure proximity detector finds **0** identity_swap episodes — confirming identity_swap
needs the **stitch + reciprocal geometry change** recipe, not distance.

## 8. Label-noise caveat

Known pairs are derived from **noisy per-ship reports** (a ship is labelled `fuel_transfer`,
not tied to a specific partner). So same-class pair "misses" may be label noise or an
unlabelled partner, not detector error. This is why §3 coverage lift is the honest metric.

## 9. Detection recipes (label-free; DIAGNOSTIC — refit per fold under E2)

From the percentiles (p90 bounds from the real run):

- **fuel_transfer:** `min_dist ≤ 0.066 km`, `med_dist ≤ 0.076 km`, `duration ≥ 600 s`,
  `shared_slow ≥ 600 s`, `mean_rel_sog ≤ 0.30 kn`; partner vessel_type ∈ {bunker, tanker, cargo}.
- **catch_transshipment:** `min_dist ≤ 0.073 km`, `med_dist ≤ 0.084 km`, `duration ≥ 600 s`,
  `shared_slow ≥ 600 s`, `mean_rel_sog ≤ 0.30 kn`; vessel_type **fishing ↔ reefer/cargo**.
- **rescue_assist:** allow larger standoff (`min_dist ≤ 0.650 km`), `duration ≥ 600 s`,
  `mean_rel_sog ≤ 0.19 kn`, **high COG alignment**, partner vessel_type ∈ {tug}.
- **identity_swap:** spatial hop within 1h exceeding ~5× the ship's median hop **and**
  `cross_stitch < self_continuation` (gain > 0) **and** reciprocal dim_bow/dim_stern change.

**All thresholds are DIAGNOSTIC ONLY.** Production thresholds must be refit per fold under
E2; reciprocity at inference comes only from predicted probabilities (E3).

## 10. E1–E10 audit

| gate | status | how |
|---|---|---|
| E1 as-of | respected | detector uses train pings only; no side-table joins; no post-track data |
| E2 nested cross-fitting | informed | recipes DIAGNOSTIC; production thresholds refit per fold |
| E3 pair-label discipline | respected | partner features from pings/registry only; pair labels never a feature; no submission |
| E4 reproducibility | extended | new script + tracked `.txt` outputs; `uv run` |
| E5 Kaggle privacy | honoured | no token, no external AIS data, no upload |
| E6 sentinel masking | applied | heading=511 / rot=−128 / nav_status=15 excluded from candidate detection |
| E7 duplicate aggregation | applied | episodes deduped by (ship_id, ts); `n_ping_pairs` counts unique bucket pairs |
| E8 balanced weights | n/a | no behaviour model trained |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | label-free detector throughout |

## 11. Deviations / waivers

**W-B4-1 (diagnostic label use on TRAIN only).** `train_labels.csv` was read **only** to
tag which TRAIN ships carry the four pairwise labels, for the recall, coverage, percentile
and stitch diagnostics in this report. No label statistic was computed on unlabelled/test
ships; no label-derived threshold/prior/pair flag is used as a feature or in any
prediction/test path; no test hand-labelling; no submission; no external data. All
label-derived tables are DIAGNOSTIC ONLY; production thresholds must be refit per fold
under E2.

## 12. Recommended next step

Carry the encounter detector forward as a **label-free pair-graph feature source** for
E3/E4 (nearest-partner distance, shared-slow time, partner vessel_type), measured under
strict `StratifiedGroupKFold` with encounter components as groups. Move `identity_swap` to
a dedicated stitch-score detector. Do **not** promote any threshold here into features
until the fold-refit (E2) step is wired in.
