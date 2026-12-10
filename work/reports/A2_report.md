# A2 — EDA & leakage-safe foundation checks

Task: `task_5ca3f3bbe197` / dispatch `ctx_3080e6a1f23a`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Python: `/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python` (3.12.13)
Status: **succeeded**. Read-only EDA. No model/feature/submission code. `train_labels.csv`
never opened. No data file modified (md5 verified unchanged vs A1 baseline).

Scripts (reproducible): `work/a2_part{1_static,2_ts,3_quality,4_asof,5_shift,5b_adv}.py`
Raw outputs: `work/a2_part{1,2,3,4,5,5b}.txt`

---

## 1. Static table / key audit

| table | rows | cols | key | notes |
|---|---:|---:|---|---|
| vessels.csv | 65,000 | 8 | `ship_id` (unique, 65,000) | no nulls; 7 vessel types, 20 flags, 8,463 owners |
| registry_history.csv | 23,684 | 5 | (`ship_id`,`date`,`field`) | 16,996 ships; 1044 distinct dates; fields = {flag,name}; **5,624 null old/new_value** |
| port_calls.csv | 97,461 | 4 | (`ship_id`,`port_id`,`arrival`) | 48,704 ships; 14 ports; arrival/departure are nanosecond ISO timestamps |
| licences.csv | 52,959 | 5 | (`ship_id`,`sector_id`,`gear`,`valid_from`) | 27,664 ships; 108 sector_ids, 3 gears; **sector_id set does not match sectors.csv (see ⚠)** |
| ports.csv | 14 | 5 | `port_id` (P01–P06/R01, P11–P16/R02) | kind ∈ {commercial, fishing, offshore_anchorage} |
| protected_zones.csv | 240 | 5 | (`zone_id`,`vertex`) | 10 zones (ZAS1–5, ZBB1–5), 24 vertices each |
| sectors.csv | 112 | 6 | `sector_id` | 56 per sea; **grid covers lat 8–24, lon 60–74 (AS) / 80–94 (BB)** |
| sample_submission.csv | 15,000 | 2 | `id` | **single placeholder label `cargo_transit` for all 15,000** (E9: never signal) |

Column dtypes (exact) captured in `a2_part1.txt`. `vessels.csv` has `has_imo` ∈ {0,1},
`year_built` 30 distinct, `length_m`/`gross_tonnage` continuous.

### Ship-set disjointness (E1/N5 prerequisite) — VERIFIED
```
train ship_ids      = 25,000
unlabelled ship_ids = 25,000
test ship_ids       = 15,000
train ∩ unlabelled  = 0
train ∩ test        = 0
unlabelled ∩ test   = 0
union               = 65,000   -> pairwise disjoint, matches 65,000 vessels
```

### vessels.csv coverage — VERIFIED complete
```
train       ships=25,000 in vessels=25,000 MISSING=0
unlabelled  ships=25,000 in vessels=25,000 MISSING=0
test        ships=15,000 in vessels=15,000 MISSING=0
vessels ships not in any ping split = 0
```
Every ship in every split has a vessels row, and there are no orphans. So `vessels.csv` is a
safe unconditional left-join on `ship_id`.

### Side-table coverage (of the 65,000 ships)
```
registry_history.csv  16,996 ships  (26.1%)  all inside the 65k set, 0 outside
port_calls.csv        48,704 ships  (74.9%)  all inside, 0 outside
licences.csv          27,664 ships  (42.6%)  all inside, 0 outside
```
Implication: registry history and licences are **sparse** — 74% / 57% of ships have no rows.
Absence must be modelled as its own flag ("no registry change", "no licence"), never as a
literal zero, or the join silently changes the meaning of "no change" vs "no data".

### Referential integrity
- `port_calls.port_id` (14 distinct) ⊆ `ports.csv` (14) — **clean**.
- `licences.sector_id` — **BROKEN (see ⚠ below)**.

### ⚠ Finding 1 — `licences.csv` sector IDs are 8.8% unresolvable against `sectors.csv`
- `licences.csv` has 108 distinct `sector_id`; only **55 of them appear verbatim in
  `sectors.csv`**. **48,314 licence rows (91.23%) resolve verbatim**; **4,645 rows (8.77%)
  do not.**
- The 4,645 unresolvable rows fall into **four** buckets (corrected — an earlier draft of this
  report mis-bucketed these):

  | bucket | rows |
  |---|---:|
  | `AS-{n}-{m}` dash dialect (e.g. `AS-1-4`) | 400 |
  | `BB-{n}-{m}` dash dialect (e.g. `BB-1-0`) | 481 |
  | AS out-of-grid (grid-format id, sector outside the 8–24° grid) | 1,611 |
  | BB out-of-grid (grid-format id, sector outside the 8–24° grid) | 2,153 |
  | **total absent** | **4,645** |

  So the **dash dialect affects BOTH seas** (`AS-{n}-{m}` 400 **and** `BB-{n}-{m}` 481,
  i.e. 881 dash rows total), and the rest (3,764) are genuinely out-of-grid ids written in the
  normal `AS{n}-{m}` / `BB{n}-{m}` format. (A previous draft wrongly stated "AS-dash 881" and
  "2,148 out-of-grid" — corrected here.)
- Cause: `sectors.csv` covers lat 8–24 only, but pings span lat −7→37 and lon up to 92. The
  licence table references sectors **outside the sectors.csv grid** (and with a different id
  convention for some of them).
- **Consequence for A3/A4:** an `licences⋈sectors` join on `sector_id` will silently drop
  8.77% of licences and mis-classify them as "unlicensed". The required normaliser must:
  (a) handle **both** dash dialects — `AS-{n}-{m}` **and** `BB-{n}-{m}`; and
  (b) route genuinely out-of-grid ids to an explicit **`OUT_OF_GRID`** bucket meaning
  **"unknown licence"**, **NOT** "unlicensed". Never coerce an unknown to a negative label.
  Reproduced by `work/scripts/a2_part6_sectors_licences.py` → `work/reports/a2_part6_output.txt`.

### ⚠ Finding 2 — sector grid covers only ~81–84% of pings
"In-grid" here means the ping's **lat AND lon are both inside** a sector bounding box
(inclusive `lat_min ≤ lat ≤ lat_max`, `lon_min ≤ lon ≤ lon_max`), checked against both
regions' sectors:

| split | pings | in-grid | in-grid % | out-of-grid % |
|---|---:|---:|---:|---:|
| train | 4,538,039 | 3,667,081 | **80.81%** | **19.19%** |
| unlabelled | 3,171,783 | 2,656,480 | **83.75%** | **16.25%** |
| test | 1,898,423 | 1,591,006 | **83.81%** | **16.19%** |

Per-split out-of-grid fractions are **train 19.19%, unlabelled 16.25%, test 16.19%** — the
earlier blanket "~19%" is replaced by these. Any per-sector aggregate must have an
`OUT_OF_GRID` bucket or it will under-count 16–19% of pings. Reproduced by
`work/scripts/a2_part6_sectors_licences.py`.

---

## 2. Timestamp audit — `ts` is Unix SECONDS (confirmed)

Targeted column read `(ship_id, ts)` only; no full-row scan.

| split | rows | ts min | ts max | window (UTC) |
|---|---:|---|---|---|
| train | 4,538,039 | 1780272761 | 1788113561 | 2026-06-01 00:12 → 2026-08-30 18:12 |
| unlabelled | 3,171,783 | 1790720266 | 1795982030 | 2026-09-29 22:17 → 2026-11-29 19:53 |
| test | 1,898,423 | 1790815834 | 1795985960 | 2026-10-01 00:50 → 2026-11-29 20:59 |

Proof of unit: interpreting `ts` as seconds gives 2026 dates matching the brief; as
milliseconds it yields 1970. Sorted first-100k diff has min 0 (duplicates) and median 34–52 s,
i.e. per-ship cadence ≈ 30–60 s. `ts` is monotonic within a ship after sort.

Track duration / cadence per ship:
| split | ships | track dur median | p90 | max | pings/ship median | p90 | max |
|---|---:|---|---|---|---|---|---|
| train | 25,000 | 1.87 d | 2.69 d | 3.50 d | 166 | 306 | 832 |
| unlabelled | 25,000 | 1.86 d | 2.68 d | 3.53 d | 117 | 213 | 583 |
| test | 15,000 | 1.86 d | 2.67 d | 3.42 d | 117 | 212 | 692 |

**Note:** train tracks are *denser* (median 166 pings/ship) than BB (117). This is a real
distribution difference, not a bug, and is exactly the kind of thing adversarial validation
in §5 flags. Track *duration* is essentially identical across splits (~1.86 d median), so
the difference is **ping rate / reception**, not voyage length.

---

## 3. Ping quality

| split | nulls | heading=511 | rot=−128 | nav_status=15 | all three | (ship_id,ts) dupes | sog range | rssi range |
|---|---|---:|---:|---:|---:|---:|---|---|
| train | **NONE** | 226,980 (5.00%) | 658,645 (14.51%) | 27,318 (0.60%) | 1,433 | 44,931 (0.99%) | −0.00→15.90 | −118.9→−40.3 |
| unlabelled | **NONE** | 157,480 (4.97%) | 459,933 (14.50%) | 19,195 (0.61%) | 909 | 31,404 (0.99%) | −0.00→13.40 | −118.0→−42.3 |
| test | **NONE** | 94,730 (4.99%) | 275,403 (14.51%) | 11,281 (0.59%) | 557 | 18,796 (0.99%) | −0.00→13.30 | −118.3→−41.2 |

- **No nulls anywhere** — all missingness is encoded as sentinels, so E6 is the *only* missing
  data mechanism. Must mask `heading=511` (5%), `rot=−128` (14.5%), `nav_status=15` (0.6%)
  before any kinematics; `rot` is the big one — a naive turn-rate on −128 would be catastrophic.
- Sentinel rates are **stable across splits** (5.00/4.97/4.99%, 14.51/14.50/14.51%) → masking
  policy transfers cleanly to test.
- **Duplicate rate is exactly 0.99% in all three splits** — confirms E7. A follow-up query
  shows train duplicates are **44,931 groups, all multiplicity exactly 2, 0 groups with a
  differing payload** → they are exact duplicate rows, so deterministic dedup on
  `(ship_id, ts)` is safe and loses no information. Raw count remains a feature (E7).
- `sog` has a tiny negative value (−0.00, float noise); clamp at 0. Max sog 15.9 kn (train) is
  plausible for a fast craft, not a sensor error.
- lat/lon ranges: train −7.06→37.76 / 62.07→83.48; test −4.74→33.89 / 71.45→91.68. BB is
  shifted east (lon 71→92 vs AS 62→83) as expected.

---

## 4. E1 as-of violation audit — evidence that E1 filters are mandatory

Per-ship track window = `[min(ts), max(ts)]` over that ship's pings. Side tables joined to the
*same split's* ships; violating rows are **counted only** (never fed to a feature).

### port_calls (post-track / overlapping calls that must be excluded)
| split | calls joined | departure ≥ track_start | arrival ≥ track_start | call overlaps track | clean (dep < start) |
|---|---:|---:|---:|---:|---:|
| train | 37,555 | **6,361 (16.9%)** | 6,014 (16.0%) | 731 (1.9%) | 31,194 (83.1%) |
| unlabelled | 37,304 | 3,963 (10.6%) | 3,611 (9.7%) | 676 (1.8%) | 33,341 (89.4%) |
| test | 22,602 | 2,472 (10.9%) | 2,251 (10.0%) | 422 (1.9%) | 20,130 (89.1%) |

**~11–17% of port calls happen at/after the track's own start.** Using them (e.g. "last port
visited", "time since departure") without the `departure < track_start` filter leaks the
future — the ship's own future destination/port is often the label-defining event. This is
the concrete, quantified reason E1 is a blocker-level gate.

### licences
| split | licences joined | valid_from after track_start | already expired before track |
|---|---:|---:|---:|
| train | 19,860 | 369 (1.9%) | 1,178 (5.9%) |
| unlabelled | 20,747 | 93 (0.4%) | 728 (3.5%) |
| test | 12,352 | 42 (0.3%) | 386 (3.1%) |

A licence that becomes valid *after* the track cannot license the track; and 3–6% are already
expired. E1's per-ping `valid_from ≤ ping_date ≤ valid_to` window is therefore not cosmetic —
track-start-only filtering still leaves in-window errors, so the check must be per ping.

### registry_history (STRICT rule enforced: `date >= date(track_start)` in UTC → excluded)
| split | rows joined | excluded under STRICT rule | of which same-day | of which later-day |
|---|---:|---:|---:|---:|
| train | 9,143 | **84** (0.92%) | 2 | 82 |
| unlabelled | 8,987 | **21** (0.23%) | 0 | 21 |
| test | 5,554 | **24** (0.43%) | 0 | 24 |

These are the numbers A3 must reproduce. The plan's enforced boundary is the **strict, UTC-pinned**
rule `date < date(track_start)`:
```sql
CAST(registry_history.date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)
```
(see `work/docs/DARKFLEET_PLAN_v2.md` §1, propagated to all five enforcement surfaces in
PROPAGATE-FIX). **For the record:** the *loose* rule `date < track_start` with the date taken at
midnight (same-day **included**) would exclude only the later-day rows, **82 / 21 / 24** — i.e. the
strict rule additionally drops the 2 same-day train rows (0 in unlabelled/test).

Small but non-zero. Note: the plan originally claimed in NOTE N2 that `registry_history` was
"de facto safe" — that claim was **wrong and is corrected in A2-FIX/DOC-FIX**. **E1's
`date < date(track_start)` filter is mandatory**: 0.2–0.9% of changes postdate the track, and the
ship's own re-flagging/renaming *during* a trip is itself a sanctions-evasion signal, so timing
matters.

---

## 5. Domain shift (features only — no labels, no sample_submission, no leaderboard)

AS = train (Arabian Sea); BB = unlabelled + test (Bay of Bengal).

### Per-ping feature summary (means / medians / p10 / p90)
| feature | AS mean | BB mean | AS med | BB med | AS p10→p90 | BB p10→p90 |
|---|---:|---:|---:|---:|---|---|
| rssi | −89.91 | −92.17 | −101.5 | −102.1 | −107.0→−59.8 | −107.2→−61.0 |
| wind_speed | 9.43 | 8.95 | 9.40 | 8.30 | 0.9→17.1 | 0.5→17.8 |
| wave_height | 1.313 | 1.259 | 1.10 | 0.90 | 0.1→2.8 | 0.1→3.0 |
| current_speed | 0.719 | 0.653 | 0.69 | 0.62 | 0.12→1.34 | 0.12→1.30 |
| dist_shore_km | 114.3 | 124.5 | 82.3 | 102.7 | 0.0→273.9 | 0.0→271.7 |
| depth_m | 1535 | 2051 | 280 | 1083 | 14→4434 | 16→5439 |
| sog | 6.81 | 5.40 | 4.90 | 3.60 | 0.7→12.9 | 0.7→10.7 |

### Per-ship aggregate (the units that actually train the model)
| feature | AS mean | BB mean | AS med | BB med | std AS | std BB |
|---|---:|---:|---:|---:|---:|---:|
| n_raw | 181.5 | 126.8 | 166 | 117 | 92.1 | 63.8 |
| n_dedup | 179.7 | 125.5 | 165 | 116 | 91.1 | 63.2 |
| rssi_mean | −89.21 | −91.65 | −95.45 | −100.19 | 14.6 | 13.9 |
| wind_mean | 9.48 | 8.99 | 9.47 | 8.62 | 4.45 | 5.15 |
| wave_mean | 1.321 | 1.269 | 1.204 | 1.046 | 0.81 | 0.96 |
| cur_mean | 0.716 | 0.652 | 0.691 | 0.620 | 0.37 | 0.38 |
| dshore_mean | 106.3 | 118.1 | 79.0 | 97.7 | 105.1 | 104.8 |
| depth_mean | 1433 | 1959 | 527 | 1152 | 1590 | 2016 |
| sog_mean | 6.53 | 5.21 | 4.79 | 3.50 | 4.67 | 3.83 |
| sog_max | 7.55 | 6.33 | 5.30 | 4.40 | 4.61 | 3.84 |
| night_frac | 0.500 | 0.500 | 0.500 | 0.500 | 0.083 | 0.094 |

`night_frac` is ~0.500±0.08 by construction in both seas — a useful *control*: it shows the
shift is not a day/night sampling artefact.

### Receiver / ping-rate
```
AS(train)  raw=4,538,039 dedup=4,493,108 dupe=0.990%  receivers S=2,851,900  T=1,686,139  (S share 62.8%)
BB(unl+t)  raw=5,070,206 dedup=5,020,006 dupe=0.990%  receivers S=3,457,380  T=1,612,826  (S share 68.2%)
AS  pings/ship mean=181.5 median=166 p90=306  mean_gap_s=895  median_gap_s=980
BB  pings/ship mean=126.8 median=117 p90=212  mean_gap_s=1277 median_gap_s=1386
```
**Receiver mix shifts**: satellite (S) share rises 62.8% → 68.2% from AS to BB, and the median
inter-ping gap grows 980 s → 1386 s. Combined with ~30% fewer pings/ship, BB has systematically
**worse terrestrial coverage**. This is a first-order confound for `going_dark`: a "gap" in BB
may be coverage loss, not deliberate dark activity. The plan's §3.1 reception-density feature
computed from *all ships in that sea* is therefore essential, and per-sea `rssi`/gap z-scores
must be fit separately (E2/W3).

### Vessel-type / flag priors (from vessels.csv, per split)
| vessel_type | train | unlabelled | test |
|---|---:|---:|---:|
| bunker | 1.56% | 1.69% | 1.64% |
| cargo | 24.05% | 21.91% | 21.41% |
| fishing | 37.92% | 43.46% | 43.29% |
| reefer | 3.44% | 3.38% | 3.32% |
| research | 9.47% | 9.66% | 10.25% |
| tanker | 22.75% | 18.80% | 19.10% |
| tug | 0.80% | 1.11% | 0.99% |

Train has **more tanker (+3.9pp) and cargo (+2.6pp)** and **fewer fishing (−5.4pp)** than BB.
The label prior is *not* transferable: cargo_transit and tanker/sub-types are enriched in AS.
This directly supports the plan's rejection of empirical-prior class weighting (E8) and its
use of uniform/balanced weights — and it means a model tuned to AS priors will over-predict
tanker/cargo classes on BB.

Flags are essentially uniform across splits (each top flag 6.4–7.1% everywhere) — no flag shift;
the shift is vessel-type and reception/geography, not flag.

### Adversarial validation (features only, per-ship, 5-fold LightGBM)
```
AUC (AS vs BB) = 0.9322      0.5 = indistinguishable, >0.7 = strong shift
top importances: sog_mean 18.3% | depth_mean 17.0% | sog_max 12.1% |
                 dshore_mean 11.4% | cur_mean 10.3% | wind_mean 7.3%
```
**AUC 0.93 is a near-perfect separator.** The sea shift is dominated by *behavioural/geographic*
features (mean speed, water depth, distance-to-shore, current), not by noise. Consequences:
1. Raw absolute levels of `sog`, `depth`, `dist_shore`, `current`, `wind`, `wave`, `rssi` must
   be **sea-relative** (within-sea z-scores / quantiles, E2/W3) or they will simply encode
   "which sea is this" and generalise poorly to the 60% of the test set that is BB.
2. Cross-sea generalisation must be *measured*, not assumed — this validates the plan's
   leave-one-region-out + temporal-holdout + adversarial-pruning requirements.
3. Feature pruning by importance should target the top adversarial separators only if they are
   *not* label-relevant; since `sog`/`depth`/`dist_shore` are genuinely informative, relativise
   rather than drop (plan §3 group 7 + §2 "drop or relativise").

---

## 6. E4 hygiene — done

- Wrote `.gitignore` excluding `*.parquet` and `*.csv` (raw data + any derived csv stays out of
  git), plus `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`, and `kaggle.json`/`.kaggle/`
  (E5: token must never be committed).
- Verified the stray file `-l`: `stat` → **Size: 0**, regular empty file, md5 = d41d8cd… (empty).
  Removed it. `git status --short` before/after confirms it is gone.
- **Did NOT `git commit`** (spec says not yet) and **did NOT modify any data file**.

### Data integrity (A1 baseline preserved)
```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa   (matches A1)
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a   (matches A1)
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba   (matches A1)
```

### git status (after)
```
?? .gitignore
?? PROBLEM_STATEMENT.md
?? starter_notebook.ipynb
```
(The `*.parquet`/`*.csv` files no longer appear — that is `.gitignore` doing its job. `-l` gone.)

---

## 7. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| **E1** as-of | **AUDITED (evidence only)** | Counted, per split, port_calls with `departure ≥ track_start` (11–17%), licence `valid_from` after start (0.3–1.9%), registry `date ≥ start` (0.2–0.9%). None of these rows were used in any feature. Report only. |
| **E2** nested cross-fitting | not exercised (no model) | Adversarial validation in §5 used plain 5-fold *only to measure shift*; it is not the modelling protocol and uses no labels. |
| **E3** pair-label discipline | N/A | No labels read, no pairs built. |
| **E4** reproducibility | **PARTIAL, as specified** | `.gitignore` written, stray `-l` removed (0-byte, verified). No commit (per spec). Env = A1 venv, md5 baseline preserved. |
| **E5** Kaggle privacy | not exercised | No upload, no token touched, no external data. `.gitignore` pre-emptively excludes `kaggle.json`. |
| **E6** sentinel masking | **QUANTIFIED** | Rates: heading=511 5.00%, rot=−128 14.51%, nav_status=15 0.60%, stable across splits. No features built; masking requirement evidenced. |
| **E7** duplicate aggregation | **QUANTIFIED** | dupe rate 0.99% in all splits; train dupes are 44,931 exact-pair groups (mult 2, 0 payload differences) → deterministic dedup safe; raw count kept as feature. |
| **E8** uniform/balanced weights | not exercised | Vessel-type prior shift (+3.9pp tanker, −5.4pp fishing AS→BB) *supports* E8; no model run. |
| **E9** no sample_submission/LB signal | **HONOURED** | sample_submission.csv inspected for *format only* via a single placeholder label (`cargo_transit`, 15,000 rows); never used as signal. No leaderboard access. See E10 waiver below. |
| **E10** audit log | **THIS TABLE** | — |

### E10 waivers (see `work/audit/E10_waivers.md`)

1. **Label-free diagnostic LightGBM** (`work/scripts/a2_part5b_adv.py`). A 5-fold LightGBM was
   fit with a synthetic target (AS=0 / BB=1) purely to **measure** the sea shift. It uses **no
   competition label**, reads no label file, and its 12 ping-derived aggregates
   (`n_raw, n_dedup, rssi_mean, rssi_med, wind_mean, wave_mean, cur_mean, dshore_mean,
   depth_mean, sog_mean, sog_max, night_frac`) are marked **DIAGNOSTIC-ONLY**. **A3/A4 must NOT
   import these aggregates as production features**; production sea-relative versions are fit
   per-fold in A5 per E2. Waived because the metric (AUC) requires a fitted model and the
   result (0.932) is decision-relevant for the plan.
2. **sample_submission.csv** was read once to confirm its format (15,000 rows, one placeholder
   label). This carries no signal (E9). **Any future format check must use
   `pd.read_csv(..., usecols=['id'])`** so the `label` column is never even loaded.

**No other waivers.** Deliberate non-actions (no commit in A2, no production model) are per spec,
not deviations.

---

## 8. Answers to the acceptance answers the coordinator asked for

**(a) Are the three ship sets disjoint?** Yes — train ∩ unlabelled ∩ test = ∅, union = 65,000
= vessels.csv. Verified from ping ids only.

**(b) Does every test ship have a vessels row?** Yes, 15,000/15,000; 0 missing in all splits.

**(c) `ts` unit?** Unix **seconds**, 2026 windows matching the brief.

**(d) Duplicate rate?** 0.99% in all three splits; exact-duplicate pairs, safe to dedup (E7).

**(e) Sentinel rates?** heading=511 5.0%, rot=−128 14.5%, nav_status=15 0.6% — stable across
splits, so E6 masking is the sole missing-data mechanism.

**(f) How big is the AS→BB shift?** Large: per-ship adversarial AUC **0.932**, driven by
`sog`/`depth`/`dist_shore`/`current`; plus receiver-mix (S 62.8%→68.2%), ping-rate (166→117/ship)
and vessel-type prior shifts (tanker +3.9pp, fishing −5.4pp in train). Sea-relative features and
cross-sea validation are mandatory, not optional.

**(g) Do E1 filters actually matter?** Yes, materially: 16.9% of train port_calls are at/after
track start, 1.9% overlap the track; 1.9% of licences begin after track start and 5.9% are
already expired. Unfiltered side-table joins would leak the future.

---

## 9. What is left (handoff)

- **A3 gate:** sectors.csv covers only lat 8–24. Per-split out-of-grid fractions are **train
  19.19%, unlabelled 16.25%, test 16.19%** (in-grid = lat AND lon inside a sector box). **8.77%
  of licence sector_ids are unresolvable** across four buckets (400 AS-dash + 481 BB-dash +
  1,611 AS out-of-grid + 2,153 BB out-of-grid). A3 must define an `OUT_OF_GRID` sector (=
  "unknown licence", **not** "unlicensed") plus a normaliser covering **both** `AS-{n}-{m}` and
  `BB-{n}-{m}` dash dialects *before* building licence/gear features.
- **A3 gate:** sparse side tables (registry 26%, licences 43% ship coverage) → presence/absence
  flags are required; "no rows" ≠ "no change". `registry_history.csv` has **5,624 null
  old_value/new_value** — use presence flags, never treat null as a value.
- **A3 gate:** `licences.gear` uses `longline` / `purse_seine` / `trawl`, while the 18-class
  label includes **`purse_seining`** — an explicit gear↔label mapping is required (do not
  string-compare `purse_seine` to `purse_seining`).
- **A5 gate:** implement sea-relative features + leave-one-region-out / temporal-holdout /
  adversarial pruning given AUC 0.93.
- Not done here by design: no features, no model, no submission, no commit.
