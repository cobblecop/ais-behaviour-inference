# FE1-FIX — licence sector join corrected (canonical sector ids + OUT_OF_GRID)

**Task** `task_ddc99c1248ab` · **Dispatch** `ctx_8c13490b89f8` · **Spec** `work/specs/FE1_FIX_spec.md`
**Baseline** `4d328fd` (FE1) · **Seed** `20261210` throughout · **Labels** never opened.

Status: **succeeded** (counts superseded by **FE1-FIX2**, see the note below and
`FE1_FIX2_report.md`).

> **FE1-FIX2 (`task_539cfc25f691`) corrected the licence counts in this report.** The dialect
> parser here dropped minus signs, so `BB-1-0` parsed as `BB1-0`: 2,981 off-grid licences were
> promoted into real cells and the off-grid total was under-reported as 1,664. The true figure is
> **4,645 of 52,959** rows, `dash_in_grid = 0`, `unparsed = 0`; licensed ships are **27,664** and
> the resulting shares are 82.0 % coverage>0 / 7.5 % expired / 24.0 % other-sector. Numbers below
> marked *(FIX2)* are the corrected ones.

---

## 1. The blocker, and why it mattered

FE1 shipped this join:

```python
sec = sector_codes(lat, lon, region)          # int16: row*7 + col   ->  0..55
...
ok = (m["sector"] == m["sector_id"]) & ...    # int  ==  'AS3-5'     ->  always False
```

The ping side produced an **integer cell code**; `licences.csv` carries a **string**
`sector_id`. The comparison could never be true, so for all 27,664 licensed ships:

| column | FE1 (broken) | FE1-FIX |
|---|---|---|
| `licence_cover_share` | identically **0** | mean 0.286 train / 0.347 unlabelled+test |
| `licence_expired_share` | identically **0** | nonzero for **7.5 %** of licensed ships |
| `licence_other_sector_share` | identically **1.0** | nonzero for **24.0 %** |
| `licence_n_rows` / `n_sectors` / `n_gears` | not distinct in meaning | unchanged source, now consistent with the match |

Three features were dead and one was inverted (`other_sector = 1` for every licensed vessel is
the exact opposite of the truth). This is a silent-failure class defect: no exception, no NaN,
plausible-looking zeros.

## 2. What was changed (`work/scripts/fe1_featurize.py`)

1. **`sector_grid(region)`** — reads the authoritative 56 cells per sea from `sectors.csv`,
   maps `(row, col) → canonical id` (`AS{r}-{c}` / `BB{r}-{c}`), and asserts 56 ids per region
   and 112 globally. The grid is no longer reconstructed from arithmetic alone.
2. **`normalise_sector_id(raw)`** — one regex canonicalises **all three dialects** actually
   present in `licences.csv`, and is asserted idempotent on canonical ids:

   | dialect | example | rows |
   |---|---|---|
   | canonical in grid | `AS3-5`, `BB0-0` | 48,314 *(FIX2)* |
   | dash dialect in grid | — | 0 *(FIX2)* |
   | out of grid (negative / out of range) | `BB-1-0`, `BB0--1`, `AS0-7` | 4,645 *(FIX2)* |
   | unparsed | — | 0 |

   Every one of the 52,959 licence rows parses; the four buckets sum to 52,959.
3. **`sector_ids(lat, lon, region, grid)`** — assigns a canonical id per ping by cell lookup,
   and a sentinel **`OUT_OF_GRID`** for anything off the 2-degree grid. Nothing is clipped into
   a neighbouring cell any more.
4. **`licence_features()`** rewritten: join on `(ship_id, canonical sector_id)` with
   `valid_from <= ping_date <= valid_to`; coverage/expired/other-sector shares now use the
   **in-grid ping count** as denominator; `OUT_OF_GRID` pings are **excluded from that
   denominator** and reported separately as `licence_out_of_grid_share`. Header-only licence
   match (ship has a licence but none for this sector) is what `other_sector` now means.
5. **New features** (Group 4): `licence_out_of_grid_share`, `licence_has_any`. Both entered the
   label-free decision rule and were **KEEP** (no label used to decide).
6. **Sector-derived features updated consistently**: `n_sectors_visited`, `sector_entropy` and
   `gap_across_sector_n` now operate on canonical ids with `OUT_OF_GRID` as one distinct area,
   so a ship that spends 30 % of its time off-grid no longer looks like it visited 30 % fewer
   sectors than it did.
7. **Six new validation checks** (§4) that would have caught the original bug on day one.

**Unchanged by design:** C2 gate (DROP never enters, RELATIVISE only via `fold_relativise()`),
owner guard (15,605 ships → NaN + `owner_feat_available=0`), Group 7 weather, E6 sentinel masking,
E7 dedup-aware rates, and every other group's feature set.

## 3. Dialects and out-of-grid counts

```
train       pings on-grid 3,628,201 / 4,493,108 (80.8%)   OUT_OF_GRID 864,907 (19.2%)
unlabelled  pings on-grid 2,628,608 / 3,140,379 (83.7%)   OUT_OF_GRID 511,771 (16.3%)
test        pings on-grid 1,573,690 / 1,879,627 (83.7%)   OUT_OF_GRID 305,937 (16.3%)

licences: 52,959 rows -> 48,314 in-grid · 4,645 off-grid · 0 unparsed   (FIX2)
```

The 4,645 off-grid licence rows reference negative or out-of-range cells (`BB-1-0`, `BB3--2`,
`AS0-7`, `AS8-4`, …). They are counted, logged and never matched — not coerced onto a neighbour.
*(The 1,664 figure quoted earlier was the artefact of a sign-dropping parser.)*

## 4. Validation (printed every run, all PASS)

> **Superseded by FE1-FIX2 / FE1-FIX3 — this block now shows the CURRENT values.** The original
> FE1-FIX text (licensed ships 27,626 · off-grid rows 1,664 · 82.1 % / 24.3 %) described the
> commit `4a38ec4` artefacts and is no longer accurate: the sign-aware parser (FE1-FIX2) and the
> W1 masking of 126 all-off-grid-licence ships (FE1-FIX3) changed every number below. The full
> current validation block, including the 134-ship NaN assertion, lives in `FE1_report.md` §6 and
> `FE1_FIX3_report.md`.

```
[PASS] licensed ships = 27664                      (was 27626 before the sign fix)
[PASS] licence_cover_share non-constant for licensed ships (n_unique=2896, sd=0.401)
[PASS] licence_cover_share is not all zero for licensed ships (82.0% have positive coverage)
[PASS] licence_expired_share not degenerate (7.5% of licensed ships have expired-sector pings)
[PASS] licence_other_sector_share not degenerate (24.0% have other-sector pings;
       was 100% under the old integer/string mismatch)
[PASS] canonical sector grid has 112 unique ids (got 112)
[PASS] normalise_sector_id is idempotent on canonical ids
[PASS] every licence sector_id parses (0 unparsed)
[PASS] licence buckets (canonical_in_grid=48314, dash_in_grid=0, out_of_grid=4645, unparsed=0)
       = 52959 of 52959
```

Per-split licence counts, **licensed ships only** (`g[h]`, FE1-FIX3 aggregation):

```
split      ships licensed covered>0 expired>0 other>0 oog>0 mean_cover
test       15000     6711      5587       338    1625  1516      0.779
train      25000     9782      7810      1099    2406  2655      0.735
unlabelled 25000    11171      9292       647    2607  2439      0.781
```

Sanity of the covered population: of the 27,664 licensed ships, 82.0 % have some in-sector
coverage, 68.6 % are fully covered, 17.5 % have none (fishing outside their licensed sectors or
dates), 7.5 % show expired-sector pings and 24.0 % show other-sector pings. Those proportions are
what a real licence-vs-behaviour mismatch looks like; identical 0/0/1 is what a broken key looks
like.

NaN policy of the licence block: the 37,366 ships holding no licence row get `licence_has_any=0`
and 0-shares ("no licence on record"); the **8** ships whose every ping is off-grid get NaN (no
in-grid denominator). Nothing is silently zero-filled.

All twelve pre-existing FE1 checks still pass unchanged (row count, split sizes, DROP absence,
RELATIVISE containment, owner guard ×4, inf scan, AST no-label-read scan).

## 5. Waivers recorded (`work/audit/E10_waivers.md`)

* **W-FE1-1 — no per-ping gear field.** `licence_*` features are **sector-and-date** quantities;
  `licence_n_gears` is a **static** attribute of the rows a ship holds. A licence valid for the
  sector and date but a different gear counts as covered. No feature claims "fished without a
  gear-valid licence". Stated in `FE1_report.md` §3.1 as well.
* **W-FE1-2 — `OUT_OF_GRID` bucket.** ~19 % of pings are off-grid and are excluded from licence
  denominators rather than attributed to "other sector", which would fabricate a label from
  missing geometry.

## 6. Artefacts (regenerated, deterministic)

```
fe39f8cb15a7029b3dfeb740ee278cfc  work/features/fe1_base.parquet          65,000 x 56   8.2 MB
efef20cb94d4ad52443e3a830971e5c6  work/features/fe1_raw_components.parquet 65,000 x 119 28.6 MB
e63967c30fc4dcb60d29ec3d53697ccd  work/features/fe1_feature_manifest.csv  115 rows
```
*(MD5s are the FE1-FIX2 artefacts; the FE1-FIX hashes were `57d6a3f8…` / `dfdba294…` /
`fee1bb01…` and are superseded.)*

* Inventory: **115 features → 53 KEEP / 55 RELATIVISE / 7 DROP** (was 113 → 52 / 54 / 7; the two
  new licence features are both KEEP).
* Two consecutive runs verified **byte-identical**: `md5sum` identical for all three artefacts and
  `cmp` identical on the full stdout log.
* Runtime ≈ 70 s, peak RSS ≈ 2.9 GB.
* No data file touched — `train_pings/unlabelled_pings/test_pings/train_labels` MD5s unchanged
  from the A1 baseline (verified below in §8).

## 7. Constraints honoured

* **No labels.** `train_labels.csv` was never opened; `label_reads_in_source()` (AST scan) passes.
  Nothing in this fix depends on any target, prior or threshold derived from labels.
* **Seed** `20261210` for every split and any resampling; no 42, no 0, no `SEED+1`.
* No model, no submission, no leaderboard, no external data, no token.
* Single clean commit; all artefacts under `work/`.

## 8. Verification commands

```bash
cd "Hack4Hack - ML Challenge 2"
.venv/bin/python work/scripts/fe1_featurize.py | tee /tmp/a.txt
.venv/bin/python work/scripts/fe1_featurize.py | tee /tmp/b.txt
cmp /tmp/a.txt /tmp/b.txt                       # byte-identical log
md5sum work/features/fe1_*.parquet work/features/fe1_feature_manifest.csv
md5sum train_pings.parquet unlabelled_pings.parquet test_pings.parquet train_labels.csv
```

## 9. Downstream note

Anything built on FE1 before this fix inherits dead licence features and an inverted
`licence_other_sector_share`. The production matrix is otherwise additive: model code keeps
gating on `c2_feature_manifest.csv`, keeps calling `fold_relativise()` for RELATIVISE columns, and
keeps the owner guard. Only the licence columns and the sector-derived counts change value.

**Next step:** run the FE1-FIX fresh-eyes review (`work/specs/FE1_FIX_REVIEW_spec.md`) before
any model training reads `fe1_base.parquet`.
