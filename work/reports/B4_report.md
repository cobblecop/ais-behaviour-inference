# B4 — Known pairwise-event verification (diagnostic)

**Script:** `work/scripts/b4_pair_events.py` (label-free encounter detector)
**Inputs:** `train_pings.parquet` (4,538,039 pings, 25,000 ships, AS) + `vessels.csv`
  + `train_labels.csv` (DIAGNOSTIC ONLY)
**Artifacts:**
- `work/reports/b4_output_full.txt` — run log (counts, P/R, coverage, percentiles, recipes)
- `work/reports/b4_episodes_full.csv` — **LABEL-FREE** per-episode table (reusable pair source)
- `work/reports/b4_episodes_diagnostic_full.csv` — label-tagged episodes (**DIAGNOSTIC ONLY**)
- `work/reports/b4_identity_stitch_full.csv` / `.txt` — identity_swap diagnostic
**Mode:** diagnostics only. No behaviour model, no submission, no production features.

> **Label-safety (B4-FIX).** Only `b4_episodes_full.csv` is a reusable pair source. The
> label-tagged `b4_episodes_diagnostic_full.csv` is **DIAGNOSTIC ONLY** and **A3/A4 MUST NOT
> import it** (it begins with a `#` comment line; read it with `pd.read_csv(path, comment='#')`
> only for a manual check). CSVs are gitignored by repo policy; they exist on disk.

> **Caveats for downstream A3/A4 (B4-FIX notes).**
> - **One representative per (ship, bucket):** to make the join duplicate-safe we keep a single
>   representative ping per `(ship_id, 10-min bucket)`, so the reported per-pair distance is the
>   representative-to-representative distance and can **miss the within-bucket closest approach**.
>   Treat `min_dist_km` as an upper bound on true separation.
> - **Regenerate-and-assert:** A3/A4 that consume `b4_episodes_full.csv` MUST first regenerate it
>   with `uv run work/scripts/b4_pair_events.py` and **assert its header has no label columns**
>   (`a_label`, `b_label`, `a_pair_lab`, `b_pair_lab`, `pair_class`) before importing.
> - **`*_quick.*` are smoke artifacts** (tiny random sample); only the `*_full.*` files are
>   authoritative.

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
- **Dedup (E7):** exact `(ship_id, ts)` duplicates are collapsed first, then **one deterministic
  representative per `(ship_id, 10-min bucket)`** (ordered by `ts, lat, lon`) is kept **before**
  the pair join. Each pair-bucket therefore contributes exactly one row, so `n_pair_buckets`,
  `shared_slow_s` and every episode percentile are computed per **unique pair-bucket** — no
  duplicate inflation.
- Exact haversine distance computed; candidate rows kept at `≤ 5 km`.
- Episodes: maximal runs of consecutive occupied buckets (a single missing bucket allowed) per
  pair with `dist ≤ threshold`; duration `(last−first)·600 + 600 s`.
- **Min-duration rule:** an episode is kept if `duration ≥ 600 s`. Because the formula adds one
  trailing bucket, **a single bucket already qualifies (600 s = 10 min)** — the rule is
  "≥ 1 bucket", not "≥ 2 buckets"; `duration_s` p10 = 600 s reflects this.
- Thresholds: **5 / 1 / 0.5 / 0.2 km**; primary = **1 km**.

## 2. Episode counts by threshold (from `b4_output_full.txt`)

```
thr=5.0km episodes=17,741  pairs=11,063
thr=1.0km episodes= 1,940  pairs= 1,046
thr=0.5km episodes= 1,197  pairs=   397
thr=0.2km episodes=   940  pairs=   183
```

## 3. Ship-level coverage (strongest evidence the detector is label-aligned)

Fraction of each class appearing in ≥1 episode @1 km vs all-ship background:

| class | ships | in ≥1 episode | coverage | lift |
|---|---:|---:|---:|---:|
| fuel_transfer | 634 | 171 | 27.0 % | **3.45×** |
| catch_transshipment | 595 | 172 | 28.9 % | **3.69×** |
| rescue_assist | 97 | 22 | 22.7 % | **2.90×** |
| identity_swap | 78 | 6 | 7.7 % | 0.98× |
| (background, all ships) | 25,000 | 1,957 | 7.8 % | 1.00× |

The three co-location classes are ~2.9–3.7× more likely than a random ship to sit in a
close encounter. `identity_swap` ≈ background (0.98×) — the correct negative result: it is
**not** a proximity event.

## 4. Pair precision / recall vs known same-class pairs @1 km (DIAGNOSTIC)

Universe = unordered pairs of same-class TRAIN ships whose AIS time windows actually
overlap (only those could ever meet). Recall is bounded by the fact that most labelled
ships meet *differently-labelled or unlabelled* partners.

| class | ships | possible overlap pairs | detected same-class pairs | all detected pairs | recall (overlap) |
|---|---:|---:|---:|---:|---:|
| fuel_transfer | 634 | 7,568 | 59 | 1,046 | 0.78 % |
| catch_transshipment | 595 | 7,335 | 50 | 1,046 | 0.68 % |
| rescue_assist | 97 | 181 | 5 | 1,046 | 2.76 % |
| identity_swap | 78 | 118 | 0 | 1,046 | 0 % |

Low same-class pair recall is **expected and not a detector failure** (see §8): a
`fuel_transfer` ship typically meets a partner that is unlabelled or carries a different
label, so it cannot appear as a "same-class pair". The **coverage lift in §3** is the
honest measure of detection quality.

## 5. Per-class metric percentiles (p10 / p50 / p90) @1 km

| class | n_pairs | min_dist p50 (km) | med_dist p50 (km) | duration p50 (s) | rel_sog p50 (kn) | shared_slow p50 (s) |
|---|---:|---:|---:|---:|---:|---:|
| fuel_transfer | 59 | 0.036 | 0.049 | 1,200 | 0.15 | 1,200 |
| catch_transshipment | 50 | 0.039 | 0.054 | 1,800 | 0.14 | 1,200 |
| rescue_assist | 5 | 0.305 | 0.451 | 1,200 | 0.10 | 1,200 |

**Draught.** The within-episode change per ship (`a_draught_delta`, `b_draught_delta`) is
**0.0 m** at p50/p90 for every class (draught is constant within a track). The meaningful
quantity is the **partner mean-draught difference** (`partner_draught_diff_m`), which p50 is
**3.1 m** (fuel_transfer), **3.4 m** (catch_transshipment) and **0.7 m** (rescue_assist). So
the partner *draught difference* separates rescue (tug alongside a small boat) from
fuel/catch (large-draught bunker/tanker/reefer pairs); the within-ship delta is uninformative.

Notable: **rescue_assist** happens at a much **larger standoff** (`min_dist` p50 = 0.305 km vs
0.036–0.039 km for fuel/catch) and has **near-perfect COG alignment**
(`mean_cog_align` p50 = 0.999, p10 = 0.998) — the tug holds station alongside the assisted
vessel.

## 6. Partner vessel_type profile (matches doctrine)

| class | side-A top types | side-B top types | expected |
|---|---|---|---|
| fuel_transfer | bunker 119, tanker 47, cargo 45 | bunker 76, cargo 67, tanker 51, fishing 15 | bunker/tanker ↔ cargo/tanker ✓ |
| catch_transshipment | fishing 298, reefer 180, research 18 | reefer 265, fishing 205, bunker 17 | fishing ↔ reefer/cargo ✓ |
| rescue_assist | fishing 37, tug 9 | tug 37, fishing 9 | tug ↔ fishing/drifter ✓ |
| identity_swap | (no co-location episodes) | — | discontinuity, not proximity ✓ |

## 7. identity_swap — discontinuity, not proximity

For all 78 known `identity_swap` ships, take the largest spatial hop within 1h and test
whether a cross-track stitch to the nearest other vessel beats self-continuation:

- per-ship max-hop **p50 / p90 / p99 = 13.7 / 23.6 / 729.1 km** vs background **7.1 / 25.1** km.
- cross-track stitch **gain > 0** for **35.9 %** of known ships — an **UPPER BOUND**: the
  nearest-ship stitch at post-jump time is taken **without** the reciprocal
  `dim_bow`/`dim_stern`/`firmware` consistency check that a real identity swap requires, so the
  true rate is ≤ 35.9 %.
- "recovered" (gain>0 **and** cross-stitch ≤5 km) for **9.0 %** (also an upper bound).

A pure proximity detector finds **0** identity_swap episodes — confirming identity_swap
needs the **stitch + reciprocal geometry change** recipe, not distance.

## 8. Label-noise caveat

Known pairs are derived from **noisy per-ship reports** (a ship is labelled `fuel_transfer`,
not tied to a specific partner). So same-class pair "misses" may be label noise or an
unlabelled partner, not detector error. This is why §3 coverage lift is the honest metric.

## 9. Detection recipes (label-free; DIAGNOSTIC — refit per fold under E2)

From the p90 bounds of the real run:

- **fuel_transfer:** `min_dist ≤ 0.069 km`, `med_dist ≤ 0.076 km`, `duration ≥ 600 s`,
  `shared_slow ≥ 600 s`, `mean_rel_sog ≤ 0.30 kn`; partner vessel_type ∈ {bunker, tanker, cargo};
  `partner_draught_diff_m ≥ ~1–2 m`.
- **catch_transshipment:** `min_dist ≤ 0.075 km`, `med_dist ≤ 0.084 km`, `duration ≥ 600 s`,
  `shared_slow ≥ 600 s`, `mean_rel_sog ≤ 0.30 kn`; vessel_type **fishing ↔ reefer/cargo**.
- **rescue_assist:** allow larger standoff (`min_dist ≤ 0.684 km`), `duration ≥ 600 s`,
  `mean_rel_sog ≤ 0.20 kn`, **high COG alignment**, partner vessel_type ∈ {tug}.
- **identity_swap:** spatial hop within 1h exceeding ~5× the ship's median hop **and**
  `cross_stitch < self_continuation` (gain > 0) **and** reciprocal dim_bow/dim_stern change.

**All thresholds are DIAGNOSTIC ONLY.** Production thresholds must be refit per fold under
E2; reciprocity at inference comes only from predicted probabilities (E3).

## 10. Rescue-recall caveat

`rescue_assist` same-class pair recall is very low (5/181). A plausible contributor is the
candidate prefilter `PAIR_SOG_FILTER = 10 kn`: a fast rescue or tow approach may involve the
rescuing vessel moving (or the assisted vessel drifting faster than covered) above the joint
slow threshold, so those geometries can be excluded before the pair join. This is a detection-
design caveat, not evidence that rescue events are absent.

## 11. E1–E10 audit

| gate | status | how |
|---|---|---|
| E1 as-of | respected | detector uses train pings only; no side-table joins; no post-track data |
| E2 nested cross-fitting | informed | recipes DIAGNOSTIC; production thresholds refit per fold |
| E3 pair-label discipline | respected | partner features from pings/registry only; pair labels never a feature; no submission |
| E4 reproducibility | extended | new script + tracked `.txt` outputs; two consecutive runs byte-identical |
| E5 Kaggle privacy | honoured | no token, no external AIS data, no upload |
| E6 sentinel masking | **n/a-as-applied (accurate)** | the detector does **not** use sentinels: the candidate SQL filters only on `sog ≤ 10 kn`, and `a_nav2_frac`/`b_nav2_frac` test `nav_status == 2`; `heading`/`rot` are carried but not used for kinematics and sentinel values are not masked because they are never consumed |
| E7 duplicate aggregation | applied | candidate pings deduped to exact `(ship_id, ts)` then to one representative per `(ship_id, bucket)` before the join; `n_pair_buckets`/`shared_slow_s`/percentiles are per unique pair-bucket |
| E8 balanced weights | n/a | no behaviour model trained |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | label-free detector throughout |

## 12. Deviations / waivers

**W-B4-1 (diagnostic label use on TRAIN only)** — recorded centrally in
`work/audit/E10_waivers.md`. `train_labels.csv` is read only to tag TRAIN pairs for the
recall/coverage/percentile/stitch diagnostics. No label statistic on unlabelled/test ships; no
label-derived threshold/prior/pair flag is a feature or test path; no test hand-labelling; no
submission; no external data. The reusable `b4_episodes_full.csv` is label-free; label tags live
only in the DIAGNOSTIC `b4_episodes_diagnostic_full.csv`. Production thresholds must be refit
per fold under E2; reciprocity at inference comes only from predicted probabilities (E3).

## 13. Recommended next step

Carry the encounter detector forward as a **label-free pair-graph feature source** for E3/E4
(nearest-partner distance, shared-slow time, partner vessel_type, partner draught difference),
measured under strict `StratifiedGroupKFold` with encounter components as groups. Move
`identity_swap` to a dedicated stitch-score detector with the reciprocal dim/firmware check.
Do **not** promote any threshold here into features until the fold-refit (E2) step is wired in.
