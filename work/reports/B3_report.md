# B3 — Arabian Sea vs Bay of Bengal domain-shift audit

> **Seed history note.** Numbers/values in this document that were produced before C1-FIX used the historical seed 42 (B3) or 0 (A2 part 5b). They are **superseded by the binding project seed 20261210**; the currently-committed B3 output and this report's AUC figures were regenerated at seed 20261210 (see `work/reports/C1_FIX_report.md`). Treat any residual '42' mention as historical context only.

Task: `task_8ea0f42b7873` / dispatch `ctx_7ad2e61e4cb2`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**.

> ## ✅ LABEL-FREE
> **This task never opened `train_labels.csv` or `sample_submission.csv`.** No label statistic,
> no label-derived feature, no test hand-labelling, no behaviour model, no submission. The domain
> discriminator (AS=0 / BB=1) is **DIAGNOSTIC ONLY** and must never become a model feature or a
> prediction. No external data, leaderboard or Kaggle token used.

Script: `work/scripts/b3_domain_shift.py` → raw output `work/reports/b3_domain_shift_output.txt`.

---

## Headline finding

**The AS↔BB shift is near-total and is embedded in *behavioural/environmental/coverage*
features, not only in raw coordinates.** Raw `lon` alone separates AS from BB almost perfectly
(KS = 0.998), but **removing raw lat/lon still leaves a geography-blind 5-fold adversarial AUC of
0.9996 ± 0.0001** — driven by *gap cadence, depth, speed and vessel size*. So dropping raw coordinates is
necessary but **not sufficient**: the per-ship behaviour features themselves carry the sea
identity and must be relativised (per-domain z-scores / quantile ranks) before they can transfer.

Contrast: **unlabelled vs test (both BB) 5-fold AUC = 0.4985 ± 0.0037** — statistically indistinguishable, which
is the sanity check that the 0.9996 is a genuine AS↔BB difference, not a random-split artefact.

## 2. Per-feature shift ranking (AS vs BB), by KS

| feature | AS mean | BB mean | AS med | BB med | KS | PSI |
|---|---:|---:|---:|---:|---:|---:|
| **lon_mean** | 72.22 | 81.46 | 72.26 | 81.41 | **0.998** | 12.43 |
| gap_gt1h | 0.014 | 0.071 | 0.004 | 0.047 | **0.699** | 3.08 |
| dt_p99 | 3514.7 | 7812.7 | 2362.3 | 5886.3 | **0.698** | 3.93 |
| dt_p90 | 1577.4 | 2893.6 | 1391.2 | 2543.6 | 0.619 | 2.64 |
| dt_max | 9714.4 | 13730.8 | 3929 | 9031 | 0.483 | 2.33 |
| n_dedup | 179.7 | 125.5 | 165 | 116 | 0.265 | 0.50 |
| n_raw | 181.5 | 126.8 | 166 | 117 | 0.265 | 0.50 |
| sog_max | 7.55 | 6.33 | 5.30 | 4.40 | 0.229 | 1.66 |
| dt_med | 861.3 | 1029.9 | 765.5 | 912.5 | 0.212 | 0.26 |
| sog_mean | 6.53 | 5.21 | 4.79 | 3.50 | 0.203 | 1.61 |
| length_m | 129.1 | 93.5 | 102.9 | 51.9 | 0.189 | 1.46 |
| loa_mean | 129.1 | 93.5 | 103.0 | 52.0 | 0.185 | 1.47 |
| gross_tonnage | 9459 | 4772 | 2549 | 474 | 0.173 | 0.59 |
| depth_mean | 1433 | 1959 | 527 | 1152 | 0.119 | 0.10 |
| wave_mean | 1.321 | 1.269 | 1.204 | 1.046 | 0.107 | 0.09 |
| T_share | 0.391 | 0.332 | 0.320 | 0.156 | 0.104 | 0.05 |
| rssi_mean | −89.2 | −91.6 | −95.4 | −100.2 | 0.092 | 0.06 |
| wind_mean | 9.48 | 8.99 | 9.47 | 8.61 | 0.096 | 0.07 |
| cur_mean | 0.716 | 0.652 | 0.691 | 0.620 | 0.084 | 0.05 |
| night_share | 0.500 | 0.500 | 0.500 | 0.500 | 0.042 | 0.03 |
| heading511_share | 0.050 | 0.050 | — | — | 0.050 | 0.04 |
| rotm128_share | 0.145 | 0.145 | — | — | 0.045 | 0.03 |

**Three shift clusters** (this is the actionable structure):
1. **Geography** — `lon_mean` KS 0.998 (AS ~72°E, BB ~81°E). Trivially separating.
2. **Coverage/cadence** — `gap_gt1h` KS 0.699, `dt_p99` 0.698, `dt_p90` 0.619, `n_dedup` 0.265.
   **BB reports ~5× more long gaps and has ~30 % fewer pings per ship** than AS. This is
   *reception coverage*, and it is the largest non-coordinate shift.
3. **Behaviour/size mix** — `sog_mean` KS 0.203, `sog_max` 0.229, `length_m` 0.189, tonnage 0.173.
   BB ships are smaller and slower on average (a genuine fleet-mix difference, not just weather).
4. **Environment (weather/current/rssi)** — modest (KS 0.084–0.119) but real; `depth_mean` is
   the biggest environment shift.

**Sentinels are NOT all stable.** `heading511_share` (KS 0.050) and `rotm128_share` (KS 0.045)
are stable cross-domain constants, and `night_share` (KS 0.042) is stable. But **`nav15_share`
has KS = 0.113** — a genuine shift (its BB median is 0.002 vs AS 0.005), so it is **not** a safe
constant: it must be **relativised (per-sea rank) or masked** before use, not treated as stable.

## 3. Domain discriminator (AS=0 / BB=1) — DIAGNOSTIC ONLY

Seeded **5-fold StratifiedKFold** (seed 20261210; mean ± std over folds), LightGBM with
`random_state=20261210, deterministic=True, force_row_wise=True`:

| variant | 5-fold AUC (mean ± std) | top drivers |
|---|---:|---|
| all features | **1.0000 ± 0.0000** | `lon_mean`, `dt_p99`, `gap_gt1h`, `dt_med`, `n_raw`, `dt_p90` |
| **geography-blind (no raw lat/lon)** | **0.9996 ± 0.0001** | `dt_med`, `dt_p90`, `dt_p99`, `sog_mean`, `depth_mean`, `track_hours`, `gap_gt1h`, `sog_std`, `length_m`, `loa_mean` |
| unlabelled vs test (both BB) — sanity | 0.4985 ± 0.0037 | (≈ chance, as expected) |

Interpretation: the two seas are **perfectly separable** even after removing coordinates, because
the *covariate distributions themselves* (reporting cadence, gap structure, depth, speed, size)
encode the sea. A model trained on AS and applied to BB without relativisation will be running
out-of-distribution on essentially every informative axis.

### Why plain `StratifiedKFold` here — and where `StratifiedGroupKFold` will be required

The domain discriminator uses **plain seeded `StratifiedKFold`** deliberately, and this is the
correct choice for *this* diagnostic:

- Each row is **one ship**, and the label is the **domain** (AS=0 / BB=1), not a behaviour class.
- Every ship exists in **exactly one split** (train, unlabelled, test), and the three ship-id
  sets are **pairwise disjoint** (verified in A2). So the domain target has **no group structure
  spanning rows** — there is no "component" that could straddle a fold boundary, hence no
  cross-domain group leakage is possible and grouping would be a no-op.
- Stratification keeps the AS/BB ratio per fold, which is what a stable AUC needs.

**`StratifiedGroupKFold` is reserved for E2/E3 behaviour modelling**, where the label is a
behaviour class and encounter pairs / connected components of the encounter graph must stay in a
single fold (a partner ship must never appear in both train and validation of the same fold).
That requirement is absent for a domain target, which is why it is not used here. Documented so
the CV choice is not mistaken for an oversight.

### Reconciliation with A2 and B1

B3's near-perfect separability is **consistent with**, not contradicting, the earlier audits —
the differences are aggregation and feature-set differences:

| quantity | A2 | B1 | B3 (this task) | why different |
|---|---|---|---|---|
| adversarial AUC | **0.932** | — | **1.0000 / 0.9996** | A2 used a 5-fold model on a *smaller* ping-level aggregate set; B3 adds **cadence/gap** features (`dt_med/p90/p99/max`, `gap_gt1h/6h`) plus raw `lat`/`lon` in the all-features variant — these are the strongest separators — and uses a different (seeded 5-fold) split. (`n_dedup` was already present in A2, so it is *not* a B3-only addition.) |
| receiver S share | 62.8 → 68.2 % | — | `T_share` **0.391 → 0.332** (i.e. S = 0.609 → 0.668) | A2 reported **pooled per-ping** shares; B3 reports the **per-ship unweighted mean** of T-share. The two agree in direction (S rises into BB) and differ only by weighting. |
| median dt | 980 / 1386 s | 710 / 828 s | `dt_med` **861 / 1030 s** | A2's median-dt figures were derived from **per-ship track duration / ping count**, *not* a true per-ping median; B1's were **pooled** over all pings; B3 is the **per-ship mean of per-ship medians** (unweighted). Same conclusion (BB cadence is coarser), different aggregation. |

So the 0.932 vs 0.9996 gap is a **feature-set effect** (adding cadence/gap), and the S-share /
dt deltas are **aggregation-weighting effects** (pooled ping-weighted vs per-ship unweighted).
Neither is a contradiction.

## 4. Pruning / relativising recommendation

### Must DROP outright (never feed a model)
- **Raw `lat`/`lon`** (and any raw coordinate-derived absolute quantity) — KS 0.998, leaks sea identity.
- **Raw port / sector / zone IDs** as categoricals — they are per-sea vocabularies (P01–P06 vs
  P11–P16, ZAS* vs ZBB*), so a one-hot is literally a "which sea" flag.
- **Raw `lon`, raw absolute distance-to-specific-port** — same reason.

### Must be RELATIVISED (per-domain z-score / quantile rank fit per fold, E2/W3)
- **Coverage/cadence**: `n_raw`, `n_dedup`, `dt_med/p90/p99/max`, `gap_gt1h/6h` — the #2 shift
  cluster. Convert to within-sea z-scores / quantile ranks, or better, express **relative to the
  local reception density of all ships in that sea** (the plan's §3.1 approach), so a gap means
  "dark for this sea's coverage" not "dark in absolute seconds".
- **Speed**: `sog_mean/std/max`, slow/fast shares — BB is systematically slower; use within-sea
  ranks.
- **Vessel size**: `length_m`, `loa_mean`, `gross_tonnage`, `draught` — BB fleet is smaller;
  rank-transform within sea (or within `vessel_type`).
- **Environment**: `wind_mean`, `wave_mean`, `cur_mean`, `cur_dir_*`, `depth_mean`, `dshore_*`,
  `rssi_*` — modest KS but must be sea-relative; fit AS statistics **per fold** (E2/W3), take
  BB statistics from unlabelled+test only (label-free).
- **Weather ratios** (`wind_cur_ratio`) are already scale-free and shift only KS 0.038 — keep as-is.

### Can be kept as numeric as-is (stable across domains)
- Sentinel/flag shares `heading511_share`, `rotm128_share`, `night_share`, plus
  `track_hours`, `year_built`, `has_imo` (KS ≤ 0.05).

### Categorical only (never numeric/ordinal)
- **`flag_code` and `vtype_code`** — these are **arbitrary global integer codes** built from a
  single global category ordering over the full `vessels.csv` (a code means the same thing in
  every split, but the *number* is meaningless). Use them as **categorical** (one-hot /
  target-encoded inside CV) only — never as ordinals and never off the numeric "keep" list.
- **NOT stable:** `nav15_share` (KS 0.113) — relativise or mask (see §2).

### Class-mix shift is UNMEASURABLE without BB labels
- BB ships have no labels. **Do not infer class priors from test predictions or leaderboard.**
- Any prior-adjustment (Saerens) must be estimated from **unlabelled *features* only** under an
  explicit, documented label-shift assumption — and dropped if not defensible (plan §5, W2).

## 5. Inputs to Workstream C validation design

- **Spatial blocks** should be defined by the strongest geographic/environmental clustering
  variables — in priority order: `depth_mean`, `dshore_mean`/`dshore_std`, `cur_dir` cluster, and
  (within AS) `lon`. These are the axes along which a random split would leak. Use spatial
  clustering (e.g. k-means on `[depth_mean, dshore_mean, cur_dir_sin, cur_dir_cos]`) to form
  blocks, not raw grid cells.
- **Temporal holdout inside AS**: the most honest split is a **forward holdout on the last 3
  weeks of the AS window ≈ 2026-08-10..2026-08-30** (train ≤ 2026-08-10, validate 2026-08-10..08-30), because B1/B2 showed AS
  track windows are ~1.9 days each spread over 2026-06-01..08-30; a *time-ordered* holdout
  exercises the same seasonal drift the leaderboard period would. Combine with
  **leave-one-region-out** inside AS (leave out one spatial block at a time).
- **Adversarial validation** is the honest proxy for the sea shift: fit the AS-vs-BB discriminator
  and, for any candidate feature set, re-check that the geography-blind AUC does not remain
  ~1.0. If a feature set still yields AUC ≈ 1.0 without coordinates, it is still leaking domain
  and must be relativised further.

## 6. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **respected** | only ping-derived per-ship summaries + static `vessels.csv` (registry is time-invariant here); **no** post-track side tables; no port_calls/licences/registry_history joins in B3 |
| E2 nested cross-fitting | **informed** | relativisation must be fit per fold (W3); no model trained |
| E3 pair-label discipline | n/a | no labels, no encounter graph |
| E4 reproducibility | **extended** | new script + output committed; `uv run` |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | **applied (prepared, not consumed)** | `heading_v`/`rot_v`/`nav_v` are prepared (sentinels 511/−128/15 nulled) for E6 compliance, but they enter **no B3 statistic**: the sentinel-*share* features count the *raw* sentinel values directly (`heading511_share`, `rotm128_share`, `nav15_share`). `nav15_share` is **not** stable (KS 0.113) and must be relativised/masked downstream |
| E7 duplicate aggregation | **applied** | per-ship `n_raw` vs `n_dedup` reported; duplicates do not inflate counts |
| E8 uniform/balanced weights | not exercised | no model |
| E9 no sample_submission/LB signal | **honoured** | never opened |
| E10 audit log | **this table** | label-free throughout |

**Label access:** **none** — `train_labels.csv` and `sample_submission.csv` were never opened.
**Waivers:** none needed (fully label-free).

## 7. What is left

- B3 complete. All findings are label-free and diagnostic.
- **A3/A4/A5 must**: drop raw coords / port-sector-zone IDs; relativise cadence, speed, size and
  environment per sea; fit AS z-scores per fold (E2); and gate every feature set on a
  geography-blind adversarial AUC that must fall well below ~1.0.
- Folded-in bookkeeping (this task): INDEX rows for the three B2-WAIVER artifacts; INDEX phase
  status strings extended to B1 / B2 / B2-WAIVER / B3; W4 wording clarified (the **waiver** is
  one-off; the **standing rule** governs future disclosed byte-identical re-runs).
