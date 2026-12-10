# A3-UNBLOCK — final documentation hygiene before A3 implementation

Task: `task_84a74ba83ba4` / dispatch `ctx_cf0300465983`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation/config only. No `train_labels.csv` opened, no label
statistic, no data file modified (MD5s unchanged vs A1 baseline), no model, no submission.

---

## 1. Broken pandas date expression → Series-safe form

**Bug confirmed:** `pd.to_datetime(ts, unit='s', utc=True).tz_convert('UTC').normalize()` raises
`TypeError: index is not a valid DatetimeIndex or PeriodIndex` on a Series, because
`tz_convert`/`normalize` are `DatetimeIndex` methods. Verified in the pinned env.

Correct Series form: `pd.to_datetime(ts, unit='s', utc=True).dt.normalize()`
(equivalent: `.dt.tz_convert('UTC').dt.normalize()`; `utc=True` already makes it UTC).
`pd.DatetimeIndex(...).tz_convert('UTC').normalize()` is kept **clearly separated** as the
index-only form.

### Updated locations (before → after)

**1.1 `work/docs/DARKFLEET_PLAN_v2.md` (line ~40)**
- **Before:** `pd.to_datetime(ts, unit='s', utc=True).tz_convert('UTC').normalize()`
- **After:**
  ```python
  pd.to_datetime(ts, unit='s', utc=True).dt.normalize()
  # equivalent: .dt.tz_convert('UTC').dt.normalize()  (utc=True above already makes it UTC)
  ```
  plus a separate note: *(DatetimeIndex-only, not for a Series:
  `pd.DatetimeIndex(...).tz_convert('UTC').normalize()`.)*

**1.2 `work/docs/MANDATORY_SPEC_BLOCK.md` (E1, line 10)**
- **Before:** `(pandas: pd.to_datetime(ts, unit='s', utc=True).tz_convert('UTC').normalize());`
- **After:** `(pandas, Series-safe: pd.to_datetime(ts, unit='s', utc=True).dt.normalize());`

**1.3 `work/reports/PROPAGATE_FIX_report.md` (lines 36 / 62 / 79)**
- All three now use `pd.to_datetime(ts, unit='s', utc=True).dt.normalize()` (the code block, the
  MANDATORY_SPEC_BLOCK "after" quote, and the §1.6 formula note).

**1.4 `work/specs/PROPAGATE_FIX_spec.md` (line 52)**
- **Before:** `... utc=True).tz_convert('UTC').normalize() so A3 is deterministic...`
- **After:** `... utc=True).dt.normalize() (Series-safe) so A3 is deterministic...`

## 2. Runnable boundary-check script

New `work/scripts/check_utc_date_boundary.py` applies the **corrected Series expression** to the
real ping `ts` column per split and asserts the strict/loose counts. It reads only
`registry_history.csv` + pings `(ship_id, ts)` — never `train_labels.csv`.

Output `work/reports/check_utc_date_boundary_output.txt`:
```
split         joined  strict  sameday  later  loose   result
train          9,143      84        2     82     82   OK
unlabelled     8,987      21        0     21     21   OK
test           5,554      24        0     24     24   OK

PASS: strict rule excludes 84 / 21 / 24 (same-day 2 / 0 / 0; later-day 82 / 21 / 24);
      loose rule excludes 82 / 21 / 24.
      The documented pandas Series expression runs without error and matches SQL.
```
Run command (documented in the docstring): `uv run work/scripts/check_utc_date_boundary.py`.

## 3. Historical specs marked SUPERSEDED

A prominent banner is now the first line of each:
- `work/specs/A2_spec.md`
- `work/specs/A2_FIX_spec.md`
- `work/specs/DOC_FIX_spec.md`

```
> **SUPERSEDED — use `work/docs/MANDATORY_SPEC_BLOCK.md` (strict UTC rule, 84/21/24).**
> This spec predates the strict `registry_history.date < date(track_start)` UTC boundary and may
> mention the looser `date < track_start` rule. Do not implement from this file; follow the
> mandatory block.
```

Loose 82/21/24 records annotated "superseded by strict 84/21/24" in
`work/reports/A2_FIX_report.md` at the plan-fix bullet (§2.4) and the E1 audit-table row.

## 4. Permanent wake-file policy (stops the dirty-git loop)

- `.gitignore` gains `work/specs/*_wake.md` with a comment: wake files stay **durable on disk
  inside the repo** (so a `/tmp` wipe cannot lose them) but are **not tracked**.
- Untracked the 9 previously-committed wake files (`git rm --cached`, files kept on disk; all
  12 wake files including A3-UNBLOCK/`*_REVIEW_wake` remain present at that time).
- `work/INDEX.md`: removed the 9 wake-file rows from the tracked-artifact table and added a
  **wake-file policy** note.
- `work/reports/PROPAGATE_FIX_report.md` §4 claim softened: it now states wake files are
  gitignored as of A3-UNBLOCK, not committed.

## 5. `work/INDEX.md` status

- A2 report status → **"A2-FIX + DOC-FIX + PROPAGATE-FIX + A3-UNBLOCK"**.
- Plan status → **"A2-FIX + DOC-FIX + PROPAGATE-FIX + A3-UNBLOCK"**.
- **No authoritative path points to `/tmp`** — the only `/tmp` text is the "migrated from
  (STALE)" column that marks the `/tmp` copies stale.

## 6. Git

Committed the fixes. `git status --short` after commit: **clean** (wake files ignored; nothing
to report). Never committed raw data, credentials, the token or `.venv`.

## 7. Data integrity (A1 baseline holds)

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```

## 8. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **YES — formula corrected** | Series-safe UTC form everywhere; runnable check asserts 84/21/24 |
| E2 nested cross-fitting | not exercised | docs only |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | **policy improved** | wake files gitignored; git stays clean; check script added |
| E5 Kaggle privacy | unchanged | no token handled |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | unchanged | — |
| E8 uniform/balanced weights | unchanged | — |
| E9 no sample_submission/LB signal | unchanged | no LB access |
| E10 audit log | **this table + `work/audit/E10_waivers.md`** | — |

**Label access:** `train_labels.csv` never opened. No label-derived statistic computed.
**Waivers:** none new (W1 diagnostic model + W2 sample_submission format read remain).

## 9. What is left

- **A3** can now proceed: every documented pandas snippet is executable, the strict UTC
  boundary is asserted by a runnable script, historical specs cannot be misread as binding, and
  git no longer dirties on wake files.
- A3 still owes the `OUT_OF_GRID` sector + both dash-dialect normaliser, the
  `purse_seine`→`purse_seining` gear map, and presence flags for the 5,624 null registry values.
- A3/A4 must not import the diagnostic aggregates from `a2_part5b_adv.py`.
