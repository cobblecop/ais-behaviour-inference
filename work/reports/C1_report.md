# C1 — Spatial / environmental OOD validation fold design

**Script:** `work/scripts/c1_make_folds.py` (seeded, deterministic, reusable)
**Seed:** `SEED=20261210` (project seed, used everywhere; never 42)
**Inputs (label-free):** `work/reports/b4_episodes_full.csv` (LABEL-FREE encounter table only;
never the diagnostic label file), `vessels.csv` (owner_id), `train_pings.parquet` (label-free
per-ship geo/env summaries), `train_labels.csv` (**ONLY to stratify train folds — W-C1-1**).
**Deliverables (under `work/reports/`):**
- `c1_folds_primary.csv` — `ship_id, fold, split_type` (NO label column)
- `c1_folds_region.csv` — `ship_id, fold, split_type` (leave-one-region-out)
- `c1_folds_temporal.csv` — `ship_id, fold, split_type` (temporal holdout)
- `c1_output.txt` — raw audit (component sizes, per-fold class counts, checks)

Downstream E2 **must** consume these folds, not make random ones.

---

## 1. Project seed policy

The one project seed is **`SEED=20261210`**, used for every split, model, resampling and
bootstrap (numpy, sklearn, LightGBM, XGBoost, CatBoost, torch, KMeans). It is recorded as a
binding line in `work/docs/MANDATORY_SPEC_BLOCK.md` and `work/docs/DARKFLEET_PLAN_v2.md`. No
seed-42 artifact remains in any C1 output.

## 2. Encounter + owner grouping (E2/E3)

Undirected graph over the **25,000 train ships only** (every train ship is pre-registered as a
singleton node so sizes are exact):

1. **Encounter edges:** from the label-free episodes at `min_dist_km ≤ 1.0` (a ≤5 km variant is a
   sensitivity option via `--episode-thr`), i.e. the B4 detector's ≤1 km / ≥10 min definition.
2. **Owner edges:** train ships sharing `owner_id` are unioned **only** when the merged component
   would stay ≤ cap; otherwise the owner link is skipped (logged).

Realised graph (from `c1_output.txt`):

```
nodes (ships in any component): 25,000
components: 17,715   max size: 100   over cap(100): 0
owner links applied: 77   skipped(over cap): 182
component-size histogram: 1:17126, 2:455, 3:46, 4:9, 5:1, 6:1, then 63..100 (one or a few each)
no component exceeded the cap; no pair-level fallback needed
```

- **Cap = 100.** No component exceeded it, so the **pair-level fallback was not triggered** (it
  is implemented and would split any over-cap component at pair level, keeping each true pair
  whole — the "giant component" guard from E3).
- **Owner grouping caveat:** 182 owners were **skipped** because merging their fleet would exceed
  the 100-ship cap. These are exactly the owners that can span folds (see §4); this is the
  documented exception, not a violation.

## 3. Primary outer CV

`StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=20261210)`, groups = encounter/owner
component id, `y` = train label **for stratification only**.

Per-fold class counts (every class ≥ 15 in every fold; no class < 8, so **no rare-class
fallback was needed** — the 3-fold fallback remains wired and would trigger automatically if any
class dropped below 8 per fold):

| label | f0 | f1 | f2 | f3 | f4 |
|---|---:|---:|---:|---:|---:|
| identity_swap | 16 | 16 | 15 | 15 | 16 |
| rescue_assist | 20 | 19 | 20 | 19 | 19 |
| gps_spoofing | 92 | 92 | 92 | 92 | 91 |
| sanctions_tanker | 88 | 88 | 88 | 87 | 87 |
| fuel_transfer | 127 | 127 | 126 | 127 | 127 |
| catch_transshipment | 119 | 119 | 119 | 119 | 119 |
| cargo_transit | 888 | 888 | 888 | 888 | 889 |
| trawling | 693 | 693 | 693 | 694 | 693 |
| tanker_transit | 692 | 692 | 692 | 693 | 692 |
| at_anchor | 567 | 567 | 568 | 567 | 568 |
| longlining | 417 | 417 | 417 | 417 | 418 |
| purse_seining | 344 | 344 | 345 | 345 | 345 |
| research_survey | 218 | 218 | 218 | 218 | 218 |
| rendezvous_wait | 202 | 201 | 202 | 202 | 202 |
| mpa_fishing | 109 | 109 | 108 | 108 | 108 |
| drifting_breakdown | 151 | 152 | 152 | 151 | 151 |
| going_dark | 115 | 116 | 116 | 116 | 116 |
| unlicensed_fishing | 142 | 142 | 141 | 142 | 141 |

Per-fold totals: exactly **5,000** each; min class-per-fold = **15**.

## 4. Fold validation

- **No encounter pair split across folds: 0** (verified over the 1,940 label-free episodes at ≤1 km).
- **Ship sets partition the 25k train ships: OK** (each ship in exactly one fold).
- **Owners spanning >1 fold: 182 / 3,336** — these are precisely the 182 owners whose merge was
  skipped to respect the 100-ship cap; documented exception. All other 3,154 owners sit wholly in
  one fold.
- Fold files carry **only** `ship_id, fold, split_type` (label-free; asserted in the script).

## 5. Secondary OOD splits (Workstream C)

**Leave-one-region-out.** KMeans(k=5, random_state=20261210) over label-free per-ship
`[lat_mean, lon_mean, depth_mean, dshore_mean, cur_dir_sin, cur_dir_cos]` (standardised).
Current direction is folded as a **circular feature** — `cur_dir_sin = mean(sin(rad current_dir))`
and `cur_dir_cos = mean(cos(rad current_dir))` — because a linear mean of degrees is meaningless
across the 0/360 wrap. lat/lon are used **only** for fold assignment, never as a model feature.
Cluster sizes c0:5835, c1:6068, c2:2954, c3:4781, c4:5362. → `c1_folds_region.csv`
(fold = cluster id). This intentionally **may** split encounter pairs across regions — it is an
OOD stress test, not the grouped CV.

**Temporal holdout.** A ship is VALID if its track **midpoint** falls in `2026-08-10..2026-08-30`,
else TRAIN. → `c1_folds_temporal.csv` (0 = train < 2026-08-10 = 19,527 ships; 1 = valid
2026-08-10..2026-08-30 = 5,473 ships). May split pairs by time (7 pairs split); documented.

## 5b. Owner-fold leakage guard (E2 binding)

The validated primary folds are **kept unchanged**. To stop owner-aggregate leakage, the script
emits `work/reports/c1_owner_fold_guard.csv` (columns `ship_id, owner_id, fold`, label-free) for
the **182 multi-fold owners** (15,605 ships). **Policy (also in `DARKFLEET_PLAN_v2.md`):** for any
ship in that file, **owner-derived features MUST NOT be used** — owner fleet size, owner mean
registry-change counts, owner type entropy, shell-owner flags, or any owner-fleet aggregate —
because such a feature computed over a fold-straddling owner leaks validation ships into training.
If an experiment needs owner features for guarded ships, E2 must instead run an alternative fold
variant that forces all owner-mates into one larger component and report the comparison.

**Guard footprint (C1-FINAL).** The guard covers **15,605 / 25,000 = 62.4 %** of train ships.
So owner-derived features are usable on only ~37.6 % of ships under the capped primary folds —
practical impact: treat owner-family features as a *low-coverage* signal and default to masking
them via the guard.

**Forced-owner sensitivity variant (`c1_folds_primary_forcedowner.csv`, SEED=20261210).** Unioning
**all** owner-mates with **no cap** (encounter links + full owner links) → **2,863 components,
max size 22,125** (a single giant component formed by transitive closure of owner+encounter
links), 1 component >100. Its 5-fold class counts are **unsafe**: one fold holds 22,125 ships vs
~719 in the others, and **`identity_swap` (≥1/fold) and `rescue_assist` (≥2/fold)** fall below
the ≥8 floor (min class-per-fold = 1). No encounter pair is split and no owner spans folds, but
the split is unusable for stable macro-F1. **Decision: E2 keeps the capped primary folds and masks
owner features via the guard.** The forced-owner file is published for transparency/comparison
only (label-free, `ship_id/fold/split_type`).

## 6. Determinism

Seeded splits + deterministic sorting (component ids by sorted ship order; fold files sorted by
`ship_id`; KMeans seeded). **Verified:** two consecutive `uv run` executions produce
**byte-identical** `c1_folds_primary.csv`, `c1_folds_region.csv`, `c1_folds_temporal.csv`,
`c1_owner_fold_guard.csv`, `c1_folds_primary_forcedowner.csv` and `c1_output.txt`.

## 7. Folded-in B4-FIX notes

- B4 report §6 rescue partner counts corrected to **tug 9 on both sides** (verified from the
  regenerated diagnostic output: a_vtype tug=9, b_vtype fishing=9).
- `work/INDEX.md` gains a **B4_FIX_REVIEW_spec** row.
- `*_quick.*` B4 artifacts noted as **smoke-only** (INDEX + B4 report).
- Added the caveat that **one representative per (ship, bucket) can miss the within-bucket closest
  approach** (`min_dist_km` is an upper bound) to the B4 report.
- Added the **A3/A4 regenerate-and-assert** requirement (regenerate the label-free CSV and assert
  its header has no label columns before importing) to the B4 report.

## 8. E1–E10 audit

| gate | status | how |
|---|---|---|
| E1 as-of | respected | no side-table value used; fold design only |
| E2 nested cross-fitting | **delivered** | StratifiedGroupKFold(5, seed 20261210), groups = capped encounter+owner components, stratified by label (fold-assignment only), rare-class fallback wired |
| E3 pair-label discipline | respected | no encounter pair split across folds (0); cap 100 with pair-level fallback available; groups logged |
| E4 reproducibility | extended | seeded, two byte-identical runs, `uv run` |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | n/a | fold design only |
| E7 duplicate aggregation | n/a here | inherits B4 dedup (episodes are duplicate-safe) |
| E8 balanced weights | n/a | no model |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | **W-C1-1** recorded in `work/audit/E10_waivers.md` |

## 9. Deviations / waivers

**W-C1-1** (in `work/audit/E10_waivers.md`): train labels are read **only** to stratify train
fold assignment. No label statistic is exported to any fold file, feature, model or test path;
the label-tagged diagnostic episode file is never imported.

- **Audit-only label statistic:** the per-fold class-count table in §3 is an **audit-only**
  diagnostic (it exists to prove stratification worked). It is **not** a fold file, not a feature,
  and not on any model/test path.
- **Temporal straddle caveat:** the temporal holdout assigns each ship by its track **midpoint**.
  A ship whose AIS track straddles 2026-08-10 is placed wholly on one side by that midpoint rule,
  so a few pings from its "other" side can leak across the boundary — acceptable for an OOD stress
  test, and it does split 7 encounter pairs by time.
- **Region/temporal OOD stress tests:** the leave-one-region-out and temporal files intentionally
  split some encounter pairs (region: 502 pairs, temporal: 7 pairs) because they model *different*
  generalisation axes (unseen geography / unseen time). They are reported alongside the grouped
  primary CV, never used as the primary split.

## 10. Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## 11. What is left / follow-up

- E2 must consume `c1_folds_primary.csv` (primary grouped CV) plus the region/temporal files for
  OOD stress tests; do not make random splits.
- **Seed closure (done in C1-FIX):** `work/scripts/b3_domain_shift.py` and
  `work/scripts/a2_part5b_adv.py` were migrated from seeds 42/0 to **SEED=20261210** and their
  outputs regenerated (see `work/reports/C1_FIX_report.md`); no active seed-42/0 remains.
