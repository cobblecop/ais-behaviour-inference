# FE1-FIX2 — sign-aware sector parsing and full licence reconciliation (BLOCKER B2)

**Task** `task_539cfc25f691` · **Dispatch** `ctx_4a0f2fb1f648` · **Spec** `work/specs/FE1_FIX2_spec.md`
**Baseline** `4a38ec4` (FE1-FIX) · **Seed** `20261210` throughout · **Labels** never opened.

Status: **succeeded**.

---

## 1. The defect

FE1-FIX canonicalised licence sector ids with

```python
_SECTOR_RE = re.compile(r"^(AS|BB)-?(\d+)-+(\d+)$")     # <- the minus sign is optional and DISCARDED
```

so `BB-1-0` matched with row `1`, `BB0--1` with col `1`, `BB3--2` with col `2`. Off-grid licences
were silently promoted into real in-grid cells, and the affected ships got coverage they do not
hold. That is worse than a missing feature: it invents a licence.

## 2. The fix

```python
_SECTOR_RE = re.compile(r"^(AS|BB)(-?\d+)-(-?\d+)$")   # signed, nothing discarded
SECTOR_ROWS, SECTOR_COLS = 8, 7                         # lat 8–24, lon 60–74 / 80–94

parse_sector_id(raw) -> (region, row, col) | None       # exact, signed
sector_in_grid(row, col) -> bool                        # 0 <= row < 8 and 0 <= col < 7
normalise_sector_id(raw) -> "AS3-5" | None              # None == OUT_OF_GRID, never a positive cell
sector_key(raw)          -> "AS3-5" | "BB[-1,0]"        # identity for STATIC counts
licence_bucket(raw)      -> canonical_in_grid | dash_in_grid | out_of_grid | unparsed
```

Exact cases asserted in the run (all PASS):

| input | parse | bucket |
|---|---|---|
| `AS3-5` | (AS, 3, 5) | canonical_in_grid |
| `BB-1-0` | (BB, **−1**, 0) | out_of_grid |
| `BB0--1` | (BB, 0, **−1**) | out_of_grid |
| `BB-1--1` | (BB, **−1**, **−1**) | out_of_grid |
| `BB3--2` | (BB, 3, **−2**) | out_of_grid |
| `AS0-7` | (AS, 0, 7) — col > 6 | out_of_grid |
| `bogus` | None | unparsed |

## 3. Reconciliation of all 52,959 licence rows

| bucket | rows |
|---|---:|
| canonical dialect, in grid | **48,314** |
| dash dialect, in grid | **0** |
| out of grid — negative row 932 · negative col 2,148 · row > 7 → 41 · col > 6 → 1,629 (components overlap, so these sum above the total) | **4,645** |
| unparsed | **0** |
| **total** | **52,959** ✓ |

* The previous report's table summed to 52,908 because 51 rows of `BB-1--1` matched none of the
  three dialect patterns and were never counted. Closed.
* `dash_in_grid = 0` is the substantive correction: every dash-dialect id (`AS-1-6`, `BB-2-0`, …)
  carries a negative component. The 881 "dash-dialect in grid" rows claimed in FE1-FIX were all
  negative-row licences that the old pattern folded onto positive rows.
* **The true off-grid count is 4,645, not 1,664** — the old figure was itself an artefact of the
  sign-dropping parser.
* 3,876 ships hold at least one off-grid licence row.

## 4. `licence_has_any` / static-count policy (W3)

One rule, applied everywhere and asserted in the run:

* `licence_has_any`, `licence_n_rows`, `licence_n_sectors`, `licence_n_gears` describe the
  **licence record**. They count every parsable row the ship holds — including off-grid rows,
  whose identity is the explicit token `BB[-1,0]`, which can never collide with a real sector id.
* The dynamic shares (`licence_cover_share`, `licence_expired_share`,
  `licence_other_sector_share`, `licence_out_of_grid_share`) describe **pings** and use in-grid
  pings and in-grid licence rows only.
* Consequence, deliberately chosen: a ship whose licences are all off-grid has
  `licence_has_any = 1`, populated static counts, and **NaN** dynamic shares — "holds licences,
  but none on the modelled grid". The alternative (0/NaN) would claim the ship holds no licence,
  which is false. *(This masking is implemented and asserted in **FE1-FIX3** for the 126 affected
  ships; at this commit only the 8 no-in-grid-ping ships were NaN.)*
* Ships holding no licence row at all: `licence_has_any = 0`, all static counts 0 (not NaN).
* 65,000 − 27,664 = 37,336 ships are in that second group.

Verified: `licence_has_any == 1` for exactly the 27,664 ships in `licences.csv`; no ship with
licence rows is left at `n_rows = 0`; no ship without rows gets a non-zero count.

## 5. RESIDUAL E7 NOTE (N2) — dt/gap features read raw ping rows

`AGG_SQL` deliberately reads **raw** ping rows: dt/gap statistics are defined on the raw timeline.
The ~0.99 % duplicate `(ship_id, ts)` rows therefore contribute `dt = 0`. Measured on train:

| quantity | value |
|---|---|
| consecutive steps with dt = 0 | **44,931** of 4,513,039 (0.996 %) |
| ships whose per-ship `dt_med` moves under de-duplication | **18,194 / 25,000** |
| mean `dt_med` raw → deduplicated | 861.3 s → 865.8 s (**+0.5 %**) |
| largest per-ship change | 486 s |

Kept as documented (not silently "fixed"), because E7's requirement — do not let duplicates inflate
coverage/ping-rate — is met: every rate, coverage, sector and licence feature is computed on the
de-duplicated point table (`read_points`), and raw counts appear only as counts (`n_raw`,
`dup_share`). The caveat is written into the module docstring and above `AGG_SQL` so it cannot be
lost.

## 6. Validation (printed every run, all PASS)

```
[PASS] sign-aware parse on exact examples (7 cases, 0 wrong: [])
[PASS] negative components survive the parse (no sign is dropped)
[PASS] licence buckets sum to the row count (canonical_in_grid=48314, dash_in_grid=0,
       out_of_grid=4645, unparsed=0) = 52959 of 52959
[PASS] no licence row is unparsed (0 unparsed)
[PASS] true off-grid licence rows = 4645 (> the 1,664 the sign-dropping parser reported)
[PASS] negative / out-of-range components never map to a positive in-grid cell
[PASS] every licence row has a static identity (in-grid id or REG[row,col])
[PASS] licence_has_any == 1 for all 27664 ships holding a licence row (got 27664)
[PASS] static counts populated for every ship with licence rows (no all-off-grid ship left at n_rows=0)
[PASS] ships with no licence row get licence_has_any=0 and zero static counts (not NaN)
[PASS] licensed ships = 27664 (expected ~27.6k)
[PASS] licence_cover_share non-constant for licensed ships (n_unique=2896, sd=0.401)
[PASS] licence_cover_share is not all zero for licensed ships (82.0% have positive coverage)
[PASS] licence_expired_share not degenerate (7.5% of licensed ships have expired-sector pings)
[PASS] licence_other_sector_share not degenerate (24.0% have other-sector pings;
       the 24.5% quoted at commit e562452 predates the FE1-FIX3 W1 masking)
[PASS] canonical sector grid has 112 unique ids (got 112)
[PASS] AST scan: no train_labels.csv read/open call in this script
```

All twelve original FE1 checks and the nine FE1-FIX licence checks still pass unchanged (row
count, split sizes, DROP absence, RELATIVISE containment, owner guard ×4, inf scan).

Per-split licence counts, **licensed ships only** (`g[h]`; the aggregation was corrected in
FE1-FIX3 — this block previously mixed all-ship `oog`/`mean_cover` with licensed counts):

```
split      ships licensed covered>0 expired>0 other>0 oog>0 mean_cover
test       15000     6711      5587       338    1625  1516      0.779
train      25000     9782      7810      1099    2406  2655      0.735
unlabelled 25000    11171      9292       647    2607  2439      0.781
```

## 7. Artefacts (regenerated, two runs byte-identical)

> **FE1-FIX3 regenerated these artefacts** (W1 masking + licensed aggregation). Current hashes:
> `4374f2a8…` base · `075ef5b5…` raw · `b7712647…` manifest. The FE1-FIX2 hashes below are kept
> for traceability.

```
fe39f8cb15a7029b3dfeb740ee278cfc  work/features/fe1_base.parquet          65,000 x 56   8.2 MB
efef20cb94d4ad52443e3a830971e5c6  work/features/fe1_raw_components.parquet 65,000 x 119 28.6 MB
e63967c30fc4dcb60d29ec3d53697ccd  work/features/fe1_feature_manifest.csv  115 rows
```

* Inventory unchanged: **115 features → 53 KEEP / 55 RELATIVISE / 7 DROP**; C2 gate, owner guard,
  Group 7 fold transform, E6/E7 handling untouched; no Group 6/8.
* Two consecutive runs verified byte-identical (`md5sum -c` + `cmp` on the full log).
* Data MD5s unchanged from the A1 baseline:
  `train_pings 92158e8c…` · `unlabelled_pings 324587a9…` · `test_pings c984c15e…` ·
  `train_labels 35c12ee6…` (never opened).

## 8. Constraints honoured

No labels opened (AST scan enforced), no label-derived anything, no data file modified, no model,
no submission, no leaderboard/external/token. Seed 20261210; nothing in this fix resamples.

## 9. What changed downstream

Ships that previously received invented coverage from a sign-dropped licence now show `other_sector`
instead. The G4 licence block and `licence_n_*` semantics are as described in §4; model code is
unaffected in shape (same 115 features, same 53/55/7 split).

**Next step:** the FE1-FIX2 fresh-eyes review (`work/specs/FE1_FIX2_REVIEW_spec.md`), then FE2
modelling on top of these features.
