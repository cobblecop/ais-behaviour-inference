# DOC-FIX — final documentation corrections before A3

Task: `task_49153d4ab9ce` / dispatch `ctx_b1a738811a14`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation-only. No `train_labels.csv` opened, no label statistic, no
data file modified (MD5 unchanged vs A1 baseline), no model, no submission.

---

## 1. registry_history as-of boundary — recomputed under BOTH rules

Computed with DuckDB over `registry_history.csv` joined to per-ship track windows
(`min(ts)` per ship). `registry_history.date` is a date (midnight); `track_start` is a Unix
seconds timestamp.

| split | registry rows joined | rule (b) STRICT: `date >= date(track_start)` → excluded | of which **same-day** | of which **later-day** | rule (a) LOOSE: `date >= track_start` (midnight, same-day included) → excluded |
|---|---:|---:|---:|---:|---:|
| train | 9,143 | **84** | 2 | 82 | 82 |
| unlabelled | 8,987 | **21** | 0 | 21 | 21 |
| test | 5,554 | **24** | 0 | 24 | 24 |

- **Rule (a)** `date < track_start` with `date` at midnight — a same-day change (00:00) is
  `<` an afternoon track start, so **same-day is INCLUDED**. Excluded = later-day only =
  **82 / 21 / 24**.
- **Rule (b)** `date < date(track_start)` — same-day is `==`, not `<`, so **same-day is
  EXCLUDED**. Excluded = same-day + later-day = **84 / 21 / 24**.

The two rules differ only by the **2 same-day train rows** (0 in unlabelled/test).

### Enforced decision (written into plan v2 §1)
The **STRICT rule (b)** is enforced, because a same-day re-flag/rename cannot be assumed to
precede the first ping:

```
keep a registry change only if
    CAST(registry_history.date AS DATE) < CAST(to_timestamp(track_start_ts) AS DATE)
```

Exact counts under the enforced rule: **84 / 21 / 24** excluded (train / unlabelled / test),
of which **2 / 0 / 0** are same-day. The misleading parenthetical (which asserted same-day was
"excluded" under `<` while the numbers were the loose ones) is removed.

### Before / after (`work/docs/DARKFLEET_PLAN_v2.md` line 31)
- **Before:** "`registry_history` is **NOT** de facto safe: A2 found **82 / 21 / 24** registry
  changes at or after track start … the same-day boundary must be decided explicitly (a change
  "on" the track-start day is post-start under `<`, and is excluded)."
- **After:** states the strict formula `date < date(track_start)`, gives **84 / 21 / 24**
  excluded with the **2 / 0 / 0** same-day and **82 / 21 / 24** later-day breakdown, and
  records that the loose rule would exclude only 82 / 21 / 24.

## 2. `work/reports/A2_report.md` line ~199 — stale "de facto safe" sentence

- **Before:** "Consistent with the plan's NOTE N2 ("registry is de facto safe") — but the filter
  is still required…"
- **After:** states the plan **previously** claimed de facto safe, that this was **wrong and is
  corrected in A2-FIX/DOC-FIX**, and that **E1's `date < date(track_start)` filter is
  mandatory**; notes the table's `date >= track_start` counts and the plan's stricter
  84 / 21 / 24.

## 3. Dangling "E4 waiver" wording removed

- **README.md** — removed "(see E4 waiver in A2_FIX_report.md)"; now points to
  `work/reports/A2_FIX_report.md §4 (E4 goal met: repo-local .venv + uv.lock)`.
- **pyproject.toml** (torch CPU-index comment) — same replacement; the note now says the
  repo-local `.venv` is built by `uv sync` and cites §4. **No waiver is invented** — there is
  none for the venv.

## 4. Script docstring — documented command now matches the pinned setup

- **Before:** `"/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" \ work/scripts/…`
- **After:** `uv run work/scripts/a2_part6_sectors_licences.py` (and repo-local
  `.venv/bin/python …` as the direct-interpreter alternative).

### Proof — `uv run work/scripts/a2_part6_sectors_licences.py` (verbatim tail)
```
  OK: matches the A2-FIX review's independent recomputation exactly.
  gears present in licences.csv: ['longline', 'purse_seine', 'trawl']

split              pings      in-grid     in%    out%
train          4,538,039    3,667,081  80.81%  19.19%
unlabelled     3,171,783    2,656,480  83.75%  16.25%
test           1,898,423    1,591,006  83.81%  16.19%
  train       in-grid 80.81%  (review expects ~80.81%)  OK
  unlabelled  in-grid 83.75%  (review expects ~83.75%)  OK
  test        in-grid 83.81%  (review expects ~83.81%)  OK
```
All hard `assert`s pass; numbers unchanged (48,314 present / 4,645 absent; 19.19 / 16.25 / 16.19).

## 5. `work/reports/A2_FIX_report.md` — uv.lock size note

- **Before:** "`uv lock`, 114 KB"
- **After:** "`uv lock`, 99,188 bytes / ~97 KiB" (verified with `wc -c uv.lock`).

## 6. `.gitignore` — stray entry removed

- Removed the stray `uv.lock.is-ok` line. `.gitignore` now has no `uv.lock` entry (the lock
  file is tracked, as intended for reproducibility).

## 7. Git handoff

Committed the doc fixes **and** all wake/spec files that were previously untracked under
`work/specs/` (committing chosen over ignoring, for durability):
`A2_FIX_REVIEW_wake.md`, `DOC_FIX_spec.md`, `DOC_FIX_wake.md`, `DOC_FIX_REVIEW_spec.md`,
plus this report and the corrected docs.

`git status --short` after commit: **clean** (below). No raw data, no credentials, no `.venv`,
no `outputs/` artifacts committed.

## 8. Data integrity (A1 baseline still holds)

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged. No `*.parquet`/`*.csv` modified, moved, renamed or deleted.

## 9. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **YES — boundary tightened** | strict `date < date(track_start)` enforced; 84/21/24 excluded |
| E2 nested cross-fitting | not exercised | docs only |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | docs corrected | README/pyproject no longer claim a waiver; §4 cited; `uv run` documented and proven |
| E5 Kaggle privacy | unchanged | no token handled |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | unchanged | — |
| E8 uniform/balanced weights | unchanged | — |
| E9 no sample_submission/LB signal | unchanged | no LB access |
| E10 audit log | **this table + `work/audit/E10_waivers.md`** | — |

**Label access:** `train_labels.csv` never opened. No label-derived statistic computed.
**Waivers:** none new (W1 diagnostic model and W2 sample_submission format read remain as
recorded in `work/audit/E10_waivers.md`).

## 10. What is left

- **A3** feature groups 1–5,7 under the corrected E1 boundary (`date < date(track_start)`),
  an `OUT_OF_GRID` sector + both dash-dialect normaliser, `purse_seine`→`purse_seining` map,
  and presence flags for the 5,624 null registry values.
- **A3/A4** must not import the diagnostic aggregates from `a2_part5b_adv.py`.
- **A4/A5/A6** per plan — unchanged.
