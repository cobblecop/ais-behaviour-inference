# PROPAGATE-FIX — make the strict registry as-of rule binding before A3

Task: `task_ac17aff29917` / dispatch `ctx_49a58be70ed3`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation/config only. No `train_labels.csv` opened, no label
statistic, no data file modified (MD5s unchanged vs A1 baseline), no model, no submission.

---

## 0. Rule recomputed in UTC (verification)

Re-ran the registry as-of counts with the **UTC-pinned** expression to confirm the numbers are
unchanged from DOC-FIX:

```sql
CAST(registry_history.date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)
```

| split | rows joined | **strict excluded** | same-day | later-day | loose excluded |
|---|---:|---:|---:|---:|---:|
| train | 9,143 | **84** | 2 | 82 | 82 |
| unlabelled | 8,987 | **21** | 0 | 21 | 21 |
| test | 5,554 | **24** | 0 | 24 | 24 |

Identical under UTC. Confirmed.

**The rule (canonical, UTC-pinned):**
```sql
-- STRICT (enforced): keep a change only if
CAST(registry_history.date AS DATE)
    < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)
```
```python
# pandas equivalent, must match DuckDB exactly (Series-safe)
pd.to_datetime(ts, unit='s', utc=True).dt.normalize()
```
Same-day = **excluded** under strict; the loose `date < track_start` (date at midnight,
same-day included) excludes only the later-day rows **82 / 21 / 24**.

---

## 1. Five enforcement surfaces — before / after

### 1.1 `work/docs/DARKFLEET_PLAN_v2.md` line 11 (§0 E1 contract)
- **Before:** "…`registry_history` require `date < track_start`; `destination` taken per-ping…"
- **After:** "…`registry_history` require **`date < date(track_start)` in UTC (STRICT)** — i.e.
  `CAST(registry_history.date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)`
  — which excludes **84/21/24** rows in train/unlabelled/test (2/0/0 same-day + 82/21/24
  later-day; the loose `date < track_start` would exclude only 82/21/24); `destination` taken
  per-ping…"

### 1.2 `work/docs/DARKFLEET_PLAN_v2.md` §3 feature group 5 (line 79)
- **Before:** "`n_flag`/`n_name` changes and days since change with `date < track_start`; owner fleet size…"
- **After:** "`n_flag`/`n_name` changes and days since change with **`date < date(track_start)`
  in UTC (STRICT; 84/21/24 excluded)**; owner fleet size…"

### 1.3 `work/docs/MANDATORY_SPEC_BLOCK.md` (E1, line 8 — pasted into every future spec)
- **Before:** "…each ping; registry_history date < track_start; destination as-of each ping, never backfilled."
- **After:** "…each ping; registry_history date < date(track_start) in UTC (strict; 84/21/24
  excluded), i.e. `CAST(date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)`
  (pandas, Series-safe: `pd.to_datetime(ts, unit='s', utc=True).dt.normalize()`);
  destination as-of each ping, never backfilled."

### 1.4 `README.md` (no-leakage summary, line 83)
- **Before:** "`registry_history` requires `date < track_start`; `destination` as-of each ping…"
- **After:** "`registry_history` requires **`date < date(track_start)` in UTC (strict)** —
  `CAST(date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)`, which
  excludes **84/21/24** rows in train/unlabelled/test (loose `date < track_start` would exclude
  only 82/21/24); `destination` as-of each ping…"

### 1.5 `work/audit/E10_waivers.md` (E1 audit row, line 61)
- **Before:** "…| 16.9% train port_calls ≥ track start; 82/21/24 registry post-start |"
- **After:** "…| 16.9% train port_calls ≥ track start; registry strict `date < date(track_start)`
  UTC excludes **84/21/24** (2/0/0 same-day + 82/21/24 later-day; loose = 82/21/24) |"

### 1.6 `work/docs/DARKFLEET_PLAN_v2.md` §1 formula block — UTC pinned
SQL now uses `AT TIME ZONE 'UTC'`, with the Series-safe pandas equivalent
`pd.to_datetime(ts, unit='s', utc=True).dt.normalize()` documented directly beneath it so
DuckDB and pandas produce identical calendar-day boundaries.

---

## 2. `work/reports/A2_report.md` registry table → STRICT counts

Replaced the table (was loose 82/21/24) with the strict counts so there is no copy-paste risk:

| split | rows joined | excluded under STRICT rule | of which same-day | of which later-day |
|---|---:|---:|---:|---:|
| train | 9,143 | **84** (0.92%) | 2 | 82 |
| unlabelled | 8,987 | **21** (0.23%) | 0 | 21 |
| test | 5,554 | **24** (0.43%) | 0 | 24 |

A note records the loose numbers (82/21/24) for provenance.

---

## 3. `work/INDEX.md` updated

- Plan status line → **"authoritative — A2-FIX + DOC-FIX + PROPAGATE-FIX"**.
- Added rows for `DOC_FIX_spec`, `DOC_FIX_wake`, `DOC_FIX_REVIEW_spec`, `DOC_FIX_REVIEW_wake`,
  `DOC_FIX_report`, and the PROPAGATE-FIX set (`PROPAGATE_FIX_spec/wake/_REVIEW_spec/_REVIEW_wake`,
  `PROPAGATE_FIX_report`).
- Updated the `work/reports/` description line to include DOC-FIX/PROPAGATE-FIX.
- **No authoritative path points to `/tmp`** — the only `/tmp` mentions are in the
  "migrated from (STALE)" column, which exists to mark the `/tmp` copies stale.

## 4. Git

Committed these fixes **and the untracked task-spec files** at the time. (As of A3-UNBLOCK, wake
files `work/specs/*_wake.md` are gitignored rather than committed — they stay durable on disk
but no longer dirty git. The wake files listed here as committed were committed before that
policy; from A3-UNBLOCK onward they are ignored.) Never committed raw data, credentials, the
token or `.venv`.

`git status --short` after commit: **clean** (nothing to report — every raw file is gitignored).

## 5. Data integrity (A1 baseline holds)

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged; no `*.parquet`/`*.csv` modified, moved, renamed or deleted.

## 6. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **YES — propagated to all 5 surfaces** | strict UTC rule + 84/21/24 everywhere; A2 table switched to strict |
| E2 nested cross-fitting | not exercised | docs only |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | unchanged | README/pyproject already point to §4 |
| E5 Kaggle privacy | unchanged | no token handled |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | unchanged | — |
| E8 uniform/balanced weights | unchanged | — |
| E9 no sample_submission/LB signal | unchanged | no LB access |
| E10 audit log | **this table + `work/audit/E10_waivers.md`** | — |

**Label access:** `train_labels.csv` never opened. No label-derived statistic computed.
**Waivers:** none new (W1 diagnostic model + W2 sample_submission format read remain as recorded).

## 7. What is left

- **A3** implements feature groups 1–5,7 against the now-binding strict UTC `date < date(track_start)`
  boundary, with the `OUT_OF_GRID` sector + both dash-dialect normaliser, the
  `purse_seine`→`purse_seining` gear map, and presence flags for the 5,624 null registry values.
- **A3/A4** must not import the diagnostic aggregates from `a2_part5b_adv.py`.
- The rule is consistent across plan §0, plan §3 (group 5), the mandatory block, README and the
  E10 audit — a future worker spec that pastes the mandatory block inherits the strict rule.
