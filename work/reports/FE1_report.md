# FE1 — Production per-ship feature pipeline (Groups 1–5, 7)

Task: `task_def367ae8205` / dispatch `ctx_4ee40b5fcb27`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (python 3.12.13, pandas 3.1.2, numpy 2.5.5, duckdb 2.0.1, shapely 2.2.0,
sklearn 1.9.1). Seed **20261210** (only used for the deterministic sort/KS helpers; no model is
trained here).
Status: **succeeded**.

> ## ✅ LABEL-FREE
> `train_labels.csv` was **never opened**. No label statistic, no label-derived feature/prior/
> threshold, no `sample_submission.csv` value, no leaderboard, no external data, no token, no model
> training, no submission. A **runtime AST scan** of the script is part of the validation gate and
> confirms there is no `read_csv`/`read_parquet`/`open` call whose path mentions the label file.
> No `*.parquet` / `*.csv` data file was modified (MD5s in §7).

Artifacts

| path | shape | size | role |
|---|---|---|---|
| `work/features/fe1_base.parquet` | 65,000 × 55 | 8.4 MB | **production matrix** — `ship_id, split, domain` + 52 model-ready features |
| `work/features/fe1_raw_components.parquet` | 65,000 × 117 | 28.3 MB | raw components for every RELATIVISE feature + diagnostic DROP columns — **never a model input** |
| `work/features/fe1_feature_manifest.csv` | 113 rows | 12 KB | `feature, group, decision (KEEP/RELATIVISE/DROP), source, ks_vs_sea, rank_auc_vs_sea, note` |
| `work/scripts/fe1_featurize.py` | — | — | the pipeline, deterministic, ~65 s |
| `work/reports/fe1_output.txt` | — | — | deterministic log |

---

## 1. Feature inventory (113 features over Groups 1–5 and 7)

| group | features | KEEP | RELATIVISE | DROP |
|---|---:|---:|---:|---:|
| 1 — track hygiene / coverage / transponder telemetry | 37 | 18 | 19 | 0 |
| 2 — kinematics / motion | 16 | 4 | 11 | 1 |
| 3 — stated intent vs observed | 14 | 8 | 6 | 0 |
| 4 — spatial side tables (E1) | 16 | 10 | 6 | 0 |
| 5 — registry / owner network (E1 strict UTC, E2 guard) | 18 | 9 | 6 | 3 |
| 7 — weather / sea-relative components | 12 | 3 | 6 | 3 |
| **total** | **113** | **52** | **54** | **7** |

Representative members per group (full list in the manifest):

* **G1** — `n_raw, n_dedup, dup_share, track_hours, dt_med/p90/p95/max, gap_gt1h/3h/6h/12h/24h,
  gap_step_km_max, gap_implied_kmh, gap_across_sector_n, gap_across_mpa_n, gap_n_gt3h,
  recv_t_share, rssi_mean/std, rssi_shore_corr, reception_density, sentinel_heading_share,
  sentinel_rot_share, sentinel_nav_share, n_firmware, n_ais_class, n_msg_type, n_dim_bow/stern,
  n_draught, n_destination, loa_mean, loa_vs_registry_m, n_sectors_visited, sector_entropy`
* **G2** — `gross_km, step_kmh_mean, sog_mean/max/slow_share, sog_calc_gap_abs, accel_abs_mean,
  jerk_abs_mean, turn_abs_mean, turn_signed_sum, heading_cog_slip_abs, depth_step_abs,
  straightness, extent_km2, anchor_swing_m, loiter_far_share`
* **G3** — `nav_anchor_moving_share, nav_underway_still_share, nav_fishing_share,
  slow_without_fishing_nav, dest_known_share, dest_bearing_err_mean, dest_closing_kmh_mean,
  night/day sog·slow·gap contrasts, night_share`
* **G4** — `frac_in_mpa, frac_slow_in_mpa, dist_mpa_boundary_km, licence_cover_share,
  licence_expired_share, licence_other_sector_share, licence_n_rows/sectors/gears,
  dist_commercial_port_km, dist_fishing_port_km, dist_anchorage_km, n_port_calls_asof,
  port_call_days_mean_asof, last_port_same_sea, days_since_prior_port_call`
* **G5** — `length_m, gross_tonnage, tonnage_per_m, year_built, draught_mean, vessel_type_code,
  flag_code, n_flag_changes, n_name_changes, days_since_reg_change, owner_shell_flag,
  owner_mean_reg_changes, owner_type_entropy, owner_feat_available` (+ `has_imo`, `draught_std`,
  `owner_fleet_size` as **DROP** diagnostics)
* **G7** — `wind_mean, wave_mean, current_speed_mean, current_dir_sin, current_dir_cos,
  sog_over_current, cur_along_cog, depth_mean/std, dist_shore_mean/min/std`

---

## 2. Gating: C2 manifest first, label-free rule for new features

The pipeline loads `work/reports/c2_feature_manifest.csv` (51 decisions, plus 7 name aliases such
as `current_speed_mean → cur_mean`, `dist_shore_mean → dshore_mean`,
`gap_gt1h → gap_gt1h_share`, `dist_anchorage_km → dist_nearest_anchorage_km`) and applies it
**verbatim**: **DROP = 7** (`sog_slow_share, draught_std, has_imo, owner_fleet_size,
wind_mean, wave_mean, current_speed_mean`), and every C2 `RELATIVISE` row stays RELATIVISE.

For the ~60 features that C2 never saw, the same **label-free** rule used in C2 decides:
`KEEP` if `KS(AS, BB) < 0.10` **and** `|AUC(per-sea rank) − 0.5| ≤ 0.05`, else `RELATIVISE`.
Both statistics are computed from the domain flag alone (which sea a ship is in) — no labels.
Result: 52 KEEP / 54 RELATIVISE / 7 DROP.

Consequence, stated plainly: **the production matrix carries only the 52 KEEP features.**
Every RELATIVISE feature is absent from `fe1_base.parquet` by design and can only enter a model
through the fold-aware transform in §4.

---

## 3. E1 as-of enforcement (measured, not asserted)

| join | rule applied | effect (train / unlabelled / test) |
|---|---|---|
| `port_calls` | `departure < track_start` (strict), no call overlapping the track | kept **31,194/37,555 · 33,341/37,304 · 20,130/22,602** ship-call links |
| `registry_history` | `date < date(track_start)` as **UTC calendar dates** (strict) | kept **9,059/9,143 · 8,966/8,987 · 5,530/5,554** changes |
| `licences` | `valid_from <= ping_date <= valid_to` **and** the ping's sector equals the licence sector | per-(ship, sector, date) coverage → `licence_cover_share` / `licence_expired_share` / `licence_other_sector_share` |
| `destination` | used **per ping**, never backfilled from the last value | `dest_bearing_err_mean`, `dest_closing_kmh_mean`, `dest_known_share` |
| `vessels.csv` | time-invariant statics → no as-of requirement | `length_m, gross_tonnage, year_built, vessel_type_code, flag_code` |

**Documented limitation (not silently skipped):** the licence table carries a `gear` column but the
ping stream has **no per-ping gear field**, so per-ping *gear equality* cannot be evaluated. The
pipeline matches on (ship, sector, date) — the part of E1 that the data can answer — and exposes
`licence_n_gears` as the only gear information available. This is stated rather than approximated.

---

## 4. Owner guard (E2) and the fold-aware RELATIVISE contract

**Owner guard.** `owner_shell_flag, owner_mean_reg_changes, owner_type_entropy` (and the DROPped
`owner_fleet_size`) are set to **NaN for all 15,605 guarded ships** (62.4 % of train, from
`work/reports/c1_owner_fold_guard.csv`), with `owner_feat_available = 0`. Unguarded ships keep the
values and `owner_feat_available = 1`. Validated in both the raw components and the production
matrix (§6) — a model can therefore *learn to use* the flag, but cannot see owner structure for a
guarded ship.

**Transform contract.** The only supported way a RELATIVISE column may reach a model:

```python
from fe1_featurize import fold_relativise
X_rel = fold_relativise(raw, train_mask, relativise_features, domain)
#  AS : quantile breakpoints fitted on the fold's TRAINING ships only
#  BB : quantile breakpoints fitted on the label-free unlabelled+test pool
#  output: per-sea quantile in [0, 1] via np.interp; never the raw value
```

Smoke test on `sog_mean, gap_gt1h, depth_mean` with a 20 %-held-out AS fold: output range
**[0.0, 1.0]**, **0 NaN**, medians ≈ 0.50 — i.e. the transform behaves as the C3 harness contract
expects. `E2` therefore stays satisfied: no global full-train normalisation is baked into any
artifact, because the artifact stores components and the fold code owns the statistics.

---

## 5. Implementation notes

* DuckDB with `set threads = 1` (deterministic aggregation order) over the raw parquet; per-ping
  window functions for `dt`, step distance, heading/COG deltas, jerk.
* **E6**: `heading=511`, `rot=-128`, `nav_status=15` are NULLed before every kinematic use; only
  their *shares* are kept as features (`sentinel_*_share`), matching C2.
* **E7**: `(ship_id, ts)` duplicates are **aggregated** (`avg`) for the point-level computations and
  the per-ship rates use `count(distinct ts)`; raw counts are kept as counts only.
* Spatial: MPA point-in-polygon per ping (shapely `contains_xy`), 2° sector grid arithmetic,
  haversine distances to the three port classes, MPA boundary distance at the mean position.
* `reception_density` is the mean number of distinct ships heard in the same (sector, day) cell —
  a coverage proxy computed **within each sea** from its own ships (train→AS, unlabelled+test→BB).
  That is the only cross-ship statistic, it is label-free, and it is per-split by construction.

---

## 6. Validation checks (all executed by the script every run)

```
[PASS] row count = 65000 (expected 65,000)
[PASS] ship_id unique across all splits
[PASS] split sizes {'test': 15000, 'train': 25000, 'unlabelled': 25000}
[PASS] no DROP column in the production matrix (found: [])
[PASS] no raw RELATIVISE column in the production matrix (found: [])
[PASS] all 54 RELATIVISE columns available as raw components
[PASS] owner guard (raw components): all 4 owner columns are NaN for the 15605 guarded ships
[PASS] owner guard (raw components): owner values intact for unguarded ships
[PASS] owner guard: owner_feat_available == 0 for every guarded ship
[PASS] owner guard: owner_feat_available == 1 for every unguarded ship
[PASS] no +/-inf in the production matrix (0 found)
[PASS] AST scan: no train_labels.csv read/open call in this script
```

NaN handling is **explicit, not silent**: 6 production columns legitimately contain NaN —
`rssi_shore_corr` (constant-rssi ships), `day_slow_share` / `night_slow_share` (no pings in that
half of the day), `days_since_prior_port_call` (no as-of port call), `last_port_same_sea` (same
reason), `owner_shell_flag` (owner guard). Trees handle these natively; the list is printed every
run so no downstream step has to guess.

---

## 7. Runtimes, sizes, determinism

* Wall clock **≈ 65 s**, peak RSS **≈ 2.9 GB** (budget was 12 GB), 6 cores but single-threaded
  DuckDB for determinism.
* Two consecutive runs are **byte-identical** (`md5sum` on stdout + output files):

```
7fa3b41bdb29d1f49edd2c218772db43  work/features/fe1_base.parquet
2be2d7ca11a31316a1b94b9ca01b1917  work/features/fe1_raw_components.parquet
c3ed842494254aeec28845030fca8547  work/features/fe1_feature_manifest.csv
```

Data MD5s (unchanged vs the A1 baseline):

```
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
006ddf2dc2058092f32a68430ad916ce  port_calls.csv      33c88ca114af4fad69afb310dca334e5  ports.csv
6301dfaba6d833543e25dfb4022b086b  protected_zones.csv 11171f9f6237756c8b5b597f337c22cc  sectors.csv
6c28775d952e7e05397a6e77dc2d0978  vessels.csv         cd9cf3b4113225ebc61e6aa7124b92b3  licences.csv
ac9b203f4ea5c2a6aa6730b24f668e93  registry_history.csv
```

---

## 8. E1–E10 audit

| gate | touched? | how |
|---|---|---|
| **E1** as-of | **enforced & counted** | port_calls `departure < track_start`; registry_history strict UTC date; licences per (ship, sector, date) validity window; destination per ping; gear-level matching impossible (§3) |
| **E2** nested cross-fitting | **prepared, not executed** | no model here. The RELATIVISE contract (§4) is the only sanctioned path, and its statistics are fitted per fold; the owner guard masks owner features for 15,605 ships and flags availability |
| **E3** pair-label discipline | n/a | Group 6 not implemented (out of scope); no labels, no partner data used |
| **E4** reproducibility | **met** | deterministic script, two runs byte-identical, artifacts committed |
| **E5** Kaggle privacy | honoured | no token, no upload, no external data |
| **E6** sentinel masking | **applied** | 511 / −128 / 15 nulled before kinematics; only shares retained |
| **E7** duplicate aggregation | **applied** | per-ping dedup by (ship_id, ts) with averaging; rates use `count(distinct ts)` |
| **E8** weights/thresholds | n/a | no model |
| **E9** no sample_submission/LB | **honoured** | never read |
| **E10** audit log | **this table** | no waiver needed — the task is fully label-free |

---

## 9. Deliberately deferred (and why)

* **Group 6 (encounter graph) and Group 8 (learned representations)** — explicitly out of scope for
  FE1; they arrive in their own tasks with their own E3 constraints.
* **Windowed straightness / purse-seine loop counters / longlining set-soak-haul phases** — FE1
  ships the cheap surrogates (`straightness`, `turn_signed_sum`, `turn_abs_mean`,
  `loiter_far_share`, `slow_without_fishing_nav`). Full pattern detectors need tuned thresholds,
  which belong with the behaviour models (E2), not in a label-free feature pass.
* **Per-ping licence gear matching** — impossible with the provided columns (§3).

## 10. Files changed

- `work/scripts/fe1_featurize.py` — new pipeline (+ `fold_relativise` contract, AST label check).
- `work/features/fe1_base.parquet`, `fe1_feature_manifest.csv` — new production artifacts
  (`fe1_raw_components.parquet` is a gitignored cache, regenerable byte-identically).
- `work/reports/fe1_output.txt` — deterministic run log.
- `work/reports/FE1_report.md` — this report.
- `work/reports/C3_FIX_report.md` — folded-in note: the 0.3176→0.3160 movement is attributed to the
  seed/categorical fixes (not "noise"), and the p ≥ 0.8 clean-subset drop 0.7222→0.6111 is
  explained as a small-subset diagnostic with ~1/18 quantisation.
- `work/reports/C3_report.md` — new §10 cross-referencing the C3-FIX changes.
- `work/INDEX.md`, `.gitignore` — FE1 rows and artifact whitelists.
