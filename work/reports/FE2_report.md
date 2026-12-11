# FE2 — LABEL-FREE Group 6 encounter graph (train AS + BB)

**Task** `task_5164e282d737` · **Dispatch** `ctx_244cd595d808` · **Spec** `work/specs/FE2_spec.md`
**Seed** `20261210` · **Folds/QL** none used · **Labels** never opened.

Status: **succeeded**.

---

## 1. Headline

| quantity | value |
|---|---|
| pings scanned | all three files — `train` 4,538,039 · `unlabelled` 3,171,783 · `test` 1,898,423 |
| candidate `(pair, 10-min bucket)` rows ≤ 5 km | **127,549** (DuckDB grid + bucket self-join, E7 dedup) |
| distinct unordered pairs | **62,277** |
| episodes @ **5 km** | 88,700 episodes · 62,277 pairs · **41,747 ships** |
| episodes @ **1 km** | 7,212 episodes · 4,560 pairs · **8,201 ships** |
| episodes @ **0.5 km** | 3,802 episodes · 1,561 pairs · 3,037 ships |
| episodes @ **0.2 km** | 2,564 episodes · 601 pairs · 1,198 ships |
| features emitted | **61**, aligned to all 65,000 `ship_id` (missing = NaN, **no imputation**) |
| Group 6 manifest | **KEEP 41 · RELATIVISE 7 · DROP 13** |
| block adversarial AUC (AS vs BB) | **0.7739** — the block is shift-prone; the manifest removes what must not ship |
| symmetry | **0 mismatches** on 8,201 ships; pair keys canonical; role expansion exactly 2 × episodes |

Episodes are defined on the **union** of both ping pools, but the two seas are geographically
disjoint, so the pair table contains **no AS–BB pair at all**: a TRAIN (AS) ship can only pair with
another TRAIN ship, and a BB test ship can only pair with a BB **unlabelled/test** ship (measured on
the shipped episodes: test↔unlabelled 34,733 + test↔test 12,668 + unlabelled↔unlabelled 33,059;
train↔train 21,818; train↔BB 0). Ships are disjoint across splits, so no ship appears twice.

## 2. Detector (reused from B4, label-free)

* 10-minute time buckets; exact `(ship_id, ts)` duplicates collapsed first (E7), then **one
  deterministic representative per `(ship_id, bucket)`** — so each pair-bucket contributes exactly
  one row and no duplicate can inflate an episode count.
* Spatial candidate generation by 0.05° grid cells (±1 cell) instead of an O(n²) KD-tree; exact
  haversine distance is then applied, thresholds 5 / 1 / 0.5 / 0.2 km.
* An episode is a maximal run of occupied buckets with at most one missing bucket; duration
  `(hi − lo) × 600 + 600 s`, so **one bucket already qualifies (600 s = 10 min)**.
* Only pings with `sog ≤ 10 kn` are candidates (a 30-knot transit is not an encounter); sentinels
  `heading = 511`, `rot = −128`, `nav_status = 15` are never used as values (E6) — only their
  absence matters, and `nav_status == 2` (not under command) is counted as a share.

## 3. Feature inventory (61)

| family | features |
|---|---|
| **counts / time** | `enc_partners_5km, enc_episodes_5km, enc_time_5km_h, enc_partners_1km, enc_episodes_1km, enc_time_1km_h, enc_partners_0p5km, enc_episodes_0p5km, enc_partners_0p2km, enc_episodes_0p2km, enc_time_0p5km_h, enc_time_0p2km_h, enc_partners_n, enc_episodes_n, enc_time_h, enc_med_dist_km, enc_min_dist_km, enc_max_duration_h` |
| **strongest partner** (closest approach) | `st_partner_dist_km, st_partner_duration_h, st_partner_rel_sog, st_partner_cog_align, st_partner_draught_diff_m, st_partner_shared_slow, st_partner_is_{cargo,fishing,tanker,research,reefer,bunker,tug}` |
| **compatibility flags** | `st_tanker_bunker, st_fishing_reefer, st_fishing_tanker, st_tug_cargo, st_tug_tanker, st_tug_assist, st_research_pair` |
| **kinematics** | `enc_rel_sog_mean, enc_cog_same_frac, enc_cog_opp_frac, enc_shared_slow_frac, enc_nav2_frac, enc_partner_nav2_frac, enc_draught_delta_max, enc_draught_delta_mean, enc_partner_draught_delta_mean` |
| **context** | `enc_dist_shore_km_mean, enc_depth_m_mean, enc_night_frac, enc_gap_pre_h_mean` |
| **identity-swap** | `enc_stitch_gain_max_m, enc_stitch_gain_mean_m, enc_stitch_gain_abs_max_m, enc_stitch_max, enc_stitch_n, enc_recip_change_n, enc_own_change_n, enc_partner_change_n, enc_own_sig_change_n, enc_partner_sig_change_n` |

Episode-level distributions (1 km primary): median duration **600 s**, median min-distance
**0.46 km**; total encounter time 2,015 h at 1 km, 23,924 h at 5 km.

## 4. Symmetry / reciprocity

| thr | pairs | ships | mirrored episode rows | mean partners/ship | symmetric |
|---:|---:|---:|---:|---:|:--:|
| 5.0 km | 62,277 | 41,747 | 177,400 | 4.25 | ✅ |
| 1.0 km | 4,560 | 8,201 | 14,424 | 1.76 | ✅ |
| 0.5 km | 1,561 | 3,037 | 7,604 | 2.50 | ✅ |
| 0.2 km | 601 | 1,198 | 5,128 | 4.28 | ✅ |

Three independent checks, all PASS:

1. **pair keys canonical** (`a_ship < b_ship`) — a pair is never emitted twice with roles swapped;
2. **role expansion is exactly 2 × episodes** (14,424 side rows for 7,212 episodes);
3. **neighbourhood reproduction** — for every one of the 8,201 ships, the partner set built from
   the undirected pair list equals the partner set actually aggregated (0 mismatches).

## 5. Shift audit for the new block (label-free)

61 features, AS vs BB, no labels involved: per-feature **KS**, **PSI**, and a seeded
(**SEED=20261210**, 5-fold `StratifiedKFold`) **adversarial LightGBM AUC** over the whole block.

**Block AUC = 0.7739** — clearly shift-prone, which is the point of the audit. The worst offenders:

```
        feature     ks    psi   as_nan_frac  bb_nan_frac
  enc_time_0p2km_h 0.3845 0.8374       0.9854       0.9792
enc_gap_pre_h_mean 0.3794 0.7516       0.9819       0.9659
 enc_partners_5km  0.3248 0.7096       0.5421       0.2425
 enc_episodes_5km  0.2576 0.3732       0.5421       0.2425
  enc_time_0p5km_h 0.2012 0.2985       0.9689       0.9435
```

**Decision rule (pre-registered in the script):** `KS ≥ 0.20 → DROP` · `0.10 ≤ KS < 0.20 →
RELATIVISE` · `KS < 0.10 → KEEP`, then a **measured degeneracy override** (≤ 2 distinct values
across all 65,000 ships and ≤ 0.1 % non-zero → DROP). Result: **KEEP 41 · RELATIVISE 7 · DROP 13**.

Drops come from two distinct causes and are labelled as such in `fe2_manifest.csv`:

* **region proxies (5)** — `enc_partners_5km, enc_episodes_5km, enc_time_0p5km_h,
  enc_time_0p2km_h, enc_gap_pre_h_mean`. The 5-km partner count differs 54 % (AS) vs 24 % (BB)
  NaN-rate: the Arabian Sea simply has a different density of slow traffic. Shipping it would teach
  the model "which sea is this", not "what is this ship doing".
* **degenerate (8)** — `enc_stitch_max, enc_stitch_n, enc_recip_change_n, enc_own_change_n,
  enc_partner_change_n, enc_own_sig_change_n, enc_partner_sig_change_n, st_tug_tanker`.
  **Finding:** `dim_bow`/`dim_stern` change for only **8 of 25,000** train ships and `firmware` /
  `ais_class` change for **0** — mid-track transponder swaps are structurally absent from this
  dataset. The identity-swap stitch/reciprocal family is therefore computed, reported, and
  **excluded from production** instead of being shipped as near-constant columns. The surviving
  identity features (`enc_stitch_gain_*` in metres) are continuous and KEEP.

RELATIVISE (7): `enc_max_duration_h, st_partner_duration_h, st_partner_rel_sog, enc_rel_sog_mean,
enc_depth_m_mean, enc_episodes_0p5km, enc_episodes_0p2km` — these reach a model **only** through
`fold_relativise()` like every other RELATIVISE column.

## 6. Fold safety (label-free; no cross-sea pairs)

The encounter block is **label-free**, and on the TRAIN side it is not even cross-split: because
the two seas are geographically disjoint there are **no AS–BB pairs**, so an AS (TRAIN) ship's
features are computed only from other AS TRAIN ships. The only cross-split pairs are within BB
(test↔unlabelled; see §1), which never enter a TRAIN row. That is safe here for one reason and one
reason only — **no label of either side is ever read**:

* `train_labels.csv` is never opened by this script (checked by review and by the absence of any
  read call; the only label-reading scripts in the repo are C3/B2, which are separate).
* No partner label, no pair label, no label-derived threshold or prior exists anywhere in the
  block, so transduction can import *information about where a ship sailed*, never *what it is*.
* C1's primary folds are ship-level SGKF over the encounter graph, so encounter components stay in
  one fold; FE2 does not alter fold assignment.
* No imputation: a ship with no partner keeps NaN, so downstream models can distinguish "no
  encounter" from "encounter of zero distance".

## 7. Artefacts

| path | content | tracking |
|---|---|---|
| `work/scripts/fe2_encounter.py` | the pipeline (`--quick` for a smoke test) | **tracked** |
| `work/features/fe2_encounter.parquet` | 65,000 × 64 = `ship_id, split, domain` + 61 features | **tracked** (`!work/features/`) |
| `work/features/fe2_manifest.csv` | 61 rows: feature, family, decision, KS, PSI, NaN rates, note | **tracked** |
| `work/reports/fe2_episodes.parquet` | 102,278 per-(pair, episode) rows, diagnostic only | not tracked (regenerable) |
| `work/reports/fe2_symmetry.csv` · `fe2_shift.csv` | reciprocity table · shift audit | **tracked** |
| `work/reports/fe2_output.txt` | deterministic log | **tracked** |

## 8. Determinism

Two consecutive full runs are **byte-identical** on every artefact:

```
9a0a5c7631c2f5ad4496599b080701e0  work/features/fe2_encounter.parquet
eb66ac4d39fe46833904f2c75dc405b4  work/features/fe2_manifest.csv
f9cec313640d52a6d2d4c299496e467e  work/reports/fe2_symmetry.csv
d1774618ed83b1e265f76b0e23cfe5a7  work/reports/fe2_shift.csv
586fd0ed54fc38ac02066d9f855fcaac  work/reports/fe2_episodes.parquet
```

Getting there took two fixes, both now permanent: **DuckDB `threads = 1`** (multi-threaded
aggregation reorders floating-point sums, exactly as FE1 already does) and an explicit
`sort_values(["a_ship","b_ship","bk"])` on the candidate frame so that tie-breaking in
`idxmin` (the "strongest partner" row) is stable. The run's wall-clock seconds are printed to the
console only and are deliberately **excluded** from the log file, so stdout differs between runs by
exactly that one line while the log is byte-stable.

Data MD5s unchanged from the A1 baseline (`train_pings 92158e8c…`, `unlabelled_pings 324587a9…`,
`test_pings c984c15e…`); `train_labels.csv` was not opened.

## 9. BASE review fixes folded in (spec item 6)

1. `BASELINE_report.md` §1: **108 = 53 KEEP (this 53 already includes the 2 categorical codes
   `vessel_type_code`, `flag_code`) + 55 RELATIVISE**.
2. §2 DROP wording corrected: the 7 DROP columns are **not** absent from the raw file — they exist
   in `fe1_raw_components.parquet` as **raw diagnostics only** and are asserted out of the trained
   matrix.
3. §7 tracking stated explicitly (submission + small metric CSVs tracked; the two probability
   parquets regenerable and untracked), and mirrored in `work/INDEX.md`.
4. `baseline_model.py`: hard guard `set(DROP) ∩ trained_columns == ∅` plus
   `len(trained) == 53 + 55`, and the dead `__i` frame and misleading `feats` use removed —
   the matrix is now literally `base[keep] ⧺ relativise(rel)`.

## 10. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of | **n/a / inherited** | Group 6 reads pings of both ships inside the encounter window only; no side-table join is added, so no as-of question arises. Partner *registry* type comes from `vessels.csv` (time-invariant statics) |
| **E2** nested cross-fitting | **respected** | no label-derived artefact, no model; the block is an input to the later nested CV; C1 fold assignment untouched |
| **E3** pair-label discipline | **applied** | partners' pings/statics only — **never** a partner label; no pair label anywhere; pairs are grouped by C1's ship-level SGKF so components stay in one fold; giant-component capping already handled in C1 |
| **E4** reproducibility | **honoured** | two runs byte-identical, log deterministic, script committed |
| **E5** Kaggle privacy | **honoured** | no token, no upload, no external data |
| **E6** sentinel masking | **applied** | `heading=511`/`rot=−128`/`nav_status=15` never used as values; `nav_status==2` counted only when valid |
| **E7** duplicates | **applied** | exact `(ship_id, ts)` collapse + one representative per `(ship_id, bucket)` before the join; episode counts come from unique pair-buckets |
| **E8** weights/thresholds | **n/a** | no model trained on behaviour labels |
| **E9** sample_submission/LB | **honoured** | never read |
| **E10** audit | **this table** | label-free; the only model in the script is the AS-vs-BB adversarial diagnostic (no labels) |

## 11. What is next

1. Feed the **41 KEEP + 7 RELATIVISE** Group 6 columns into the Section 5 model beside FE1's block,
   gating on both manifests.
2. The 5 region-proxy drops suggest the encounter *density* features are unusable as-is; if the
   encounter signal matters, the natural follow-up is a per-sea-normalised partner count (a
   RELATIVISE treatment) rather than raw counts — a candidate for the next FE pass.
3. `identity_swap` remains unsupported by transponder evidence in this dataset; if the class is to
   be separated, it needs behavioural sequence features (Group 8), not geometry stitching.
