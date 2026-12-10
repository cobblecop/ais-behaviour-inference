# FE1-FIX3 — all-off-grid licence policy, licensed aggregation, superseded report blocks

**Task** `task_5677a7b3032c` · **Dispatch** `ctx_1d4379a4ec00` · **Spec** `work/specs/FE1_FIX3_spec.md`
**Baseline** `04d9c6e` (FE1-FIX2) · **Seed** `20261210` · **Labels** never opened.

Status: **succeeded**.

---

## 1. W1 — the all-off-grid licence policy is now implemented, not just documented

FE1-FIX2 documented the rule ("a ship whose licence rows are all off-grid keeps `has_any=1`,
populated static counts, NaN dynamic shares") but only the 8 ships with **no in-grid ping** ended
up NaN. The 126 ships that hold licence rows which are all off-grid still reported
`licence_cover_share = 0`, `licence_expired_share = 0`, `licence_other_sector_share = 0` — which
reads as *"licensed, and compliant everywhere"* when the truth is *"holds licences that cannot
cover anything on the modelled grid"*.

Implemented:

```python
DYNAMIC = ("licence_cover_share", "licence_expired_share",
           "licence_other_sector_share", "licence_out_of_grid_share")
has_in_grid = lic.loc[lic["sector_norm"].notna(), "ship_id"].unique()
all_offgrid_only = out.index.difference(has_in_grid) ∩ {has_any == 1}
out.loc[all_offgrid_only, DYNAMIC] = np.nan     # has_any and static counts untouched
```

Per split: **train 45 · unlabelled 52 · test 29 = 126 ships masked**. Combined with the 8 ships
that have no in-grid ping at all, exactly **134 ships** now carry NaN in the four dynamic licence
columns, and no other ship does.

| aspect | before FE1-FIX3 | after |
|---|---|---|
| ships with NaN dynamic licence shares | 8 | **134** (126 masked + 8 no in-grid ping) |
| `licence_has_any` for the 126 | 1 | 1 (unchanged) |
| static counts for the 126 | populated | populated (unchanged) |
| licensed ships with other-sector pings | 24.5 % | **24.0 %** (the 126 are no longer counted as measured) |

`licence_out_of_grid_share` is **kept defined for ships with no licence row at all**
(`has_any = 0`): it is a ping-side spatial share — where the ship went — not a statement about
what it holds. That choice is stated in the log line and in `FE1_report.md` §3.1.

## 2. W2 — per-split aggregation corrected

The INFO block computed `oog>0` and `mean_cover` over **all** ships in the split while every other
column counted licensed ships only. It now applies `g[h]` and prints a second, explicitly labelled
all-ship block:

```
  [INFO] per split — LICENSED ships only (has_any=1):
    split      ships licensed covered>0 expired>0 other>0 oog>0 mean_cover
    test       15000     6711      5587       338    1625  1516      0.779
    train      25000     9782      7810      1099    2406  2655      0.735
    unlabelled 25000    11171      9292       647    2607  2439      0.781
  [INFO] per split — ALL ships (context only; oog is a ping-side spatial share and is defined
         for unlicensed ships too):
    test       n=15000 all_oog>0= 4643 all_mean_oog=0.136 all_mean_cover=0.348
    train      n=25000 all_oog>0= 9267 all_mean_oog=0.162 all_mean_cover=0.287
    unlabelled n=25000 all_oog>0= 7827 all_mean_oog=0.138 all_mean_cover=0.348
```

Licensed `oog>0` values (1,516 / 2,655 / 2,439) are lower than the all-ship ones (4,643 / 9,267 /
7,827) exactly because `licence_out_of_grid_share` is nonzero for unlicensed ships — the two
quantities were previously conflated.

## 3. W3 — superseded numbers replaced

| location | old | now |
|---|---|---|
| `FE1_report.md` §6 validation block | `licensed ships = 27626`, `1664`, 82.1 %, 24.3 % | 27,664 · 4,645 · 82.0 % · 24.0 % (+ nine FIX2/FIX3 checks) |
| `FE1_report.md` §6 per-split block | all-ship `oog`/`mean_cover` mixed with licensed counts | licensed-only table + separate all-ship context |
| `FE1_FIX_report.md` §4 | `27626` / `1664` / 82.1 % / 24.3 % block | marked **superseded**, replaced with current values |
| `FE1_FIX_report.md` §1 table | 24.3 % | 24.0 % |
| `FE1_FIX2_report.md` §6 | 24.5 %, mixed aggregation, FE1-FIX2 hashes | 24.0 %, `g[h]` table, hashes marked superseded |

## 4. N1 — NaN column count corrected

The report claimed **14** production columns contain NaN. The actual count is **10**:
6 non-licence (`rssi_shore_corr`, `day_slow_share`, `night_slow_share`,
`days_since_prior_port_call`, `last_port_same_sea`, `owner_shell_flag`) + the **4 dynamic licence
shares**. The static licence counts are filled 0, never NaN, so they never appeared in the list.
Both the report and the runtime `[INFO]` line now say 10.

## 5. N3 / N4 — manifest note and dead code

* `STATIC_NOTE` now attaches an explicit note to the manifest row of `licence_n_sectors`:
  *"counts distinct licence identities the ship holds, INCLUDING off-grid ones as `REG[row,col]`
  tokens (e.g. `BB[-1,0]`); not a count of in-grid sectors visited"*, plus matching notes for
  `licence_n_rows` and `licence_has_any`. These notes override the generic decision note so the
  semantics cannot drift.
* The dead `n_rec_ships = int(raw_lic.notna().shape[0])` line is removed.

## 6. Validation — 35 checks, all PASS

New in this task (all PASS):

```
[PASS] all-off-grid licensed ships = 126 (expected 126)
[PASS] W1: all 4 dynamic licence shares are NaN for every all-off-grid-licence ship
[PASS] W1: those ships keep licence_has_any = 1
[PASS] W1: their static counts (n_rows/n_sectors/n_gears) stay populated
[PASS] only the 8 ships with zero in-grid pings still have NaN dynamic shares
[PASS] every ship with an in-grid licence row and in-grid pings has a defined dynamic block
```

Everything from FE1 (12 checks), FE1-FIX (9 licence checks) and FE1-FIX2 (sign-aware parse, bucket
reconciliation, static policy) still passes unchanged: row count 65,000, split sizes, no DROP in
the production matrix, all 55 RELATIVISE columns present as raw components, owner guard ×4, no
±inf, AST no-label-read scan.

```
[INFO] production columns containing NaN (10 of 54): rssi_shore_corr, day_slow_share,
       night_slow_share, days_since_prior_port_call, last_port_same_sea, licence_cover_share,
       licence_expired_share, licence_other_sector_share, licence_out_of_grid_share,
       owner_shell_flag
```

## 7. Artefacts (regenerated, two runs byte-identical)

```
4374f2a888df620809202e1e633737af  work/features/fe1_base.parquet          65,000 x 56   8.2 MB
075ef5b555fee5136717d3c513f2f0ec  work/features/fe1_raw_components.parquet 65,000 x 119 28.6 MB
b77126470a799d8b9076d1b8a0a7bd87  work/features/fe1_feature_manifest.csv  115 rows
```

* Inventory unchanged: **115 features → 53 KEEP / 55 RELATIVISE / 7 DROP**; C2 gate, owner guard,
  Group 7 fold transform, E6/E7 handling untouched; no Groups 6/8.
* Two consecutive runs verified byte-identical (`md5sum` on all three artefacts, `cmp` on the full
  stdout log).
* Data MD5s unchanged from the A1 baseline: `train_pings 92158e8c…` · `unlabelled_pings 324587a9…`
  · `test_pings c984c15e…` · `train_labels 35c12ee6…` (never opened).

## 8. Constraints honoured (E1–E10)

No labels read (AST scan enforced), no label-derived feature/prior/threshold, no data file
modified, no model, no submission, no `sample_submission` value, no leaderboard, no external data,
no token. Seed `20261210`; nothing here resamples. E10 waivers on file: **W-FE1-1** (no per-ping
gear field), **W-FE1-2** (`OUT_OF_GRID` bucket), **W-FE1-3** (dt/gap on the raw timeline).

## 9. What is left

The feature pipeline is now consistent with its own documentation. Remaining: the FE1-FIX3
fresh-eyes review (`work/specs/FE1_FIX3_REVIEW_spec.md`), then FE2 modelling, which must gate on
`c2_feature_manifest.csv`, call `fold_relativise()` for the 55 RELATIVISE columns, and treat NaN in
the four dynamic licence shares as "undefined", not zero.
