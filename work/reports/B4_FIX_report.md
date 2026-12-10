# B4-FIX — label-safe episode table, dedup, and claim corrections

Task: `task_e369da98b517` / dispatch `ctx_77f8b7abeefe`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Detector content unchanged in intent; outputs made label-safe, deduped,
deterministic, and report claims corrected.

> **Label use remains TRAIN-only and diagnostic.** No label statistic on unlabelled/test ships;
> no label-derived feature/model/threshold/test path; no test hand-labelling; no submission;
> no external data; no `*.parquet`/`*.csv` data modified (MD5s match A1 baseline).

---

## 1. Label-safe episode output (review W2)

- `work/scripts/b4_pair_events.py` now writes **two** files:
  - `b4_episodes_<tag>.csv` — **LABEL-FREE**: all label-derived columns dropped
    (`a_label`, `b_label`, `a_pair_lab`, `b_pair_lab`, `pair_class`). This is the **only**
    reusable pair source for A3/A4.
  - `b4_episodes_diagnostic_<tag>.csv` — label-tagged episodes, prefixed with a `#` comment line
    "DIAGNOSTIC ONLY - label-tagged episodes. A3/A4 MUST NOT import this file."
- Header note added to the B4 report + `work/INDEX.md` rows stating A3/A4 must not import the
  diagnostic file.
- Verified: the label-free CSV header contains **no** label column; the diagnostic CSV contains
  the five label columns.

## 2. Central waiver (review W1)

- **W-B4-1** added to `work/audit/E10_waivers.md`: records the TRAIN-only diagnostic pairwise
  label use, that labels identify known TRAIN pairs only, that no label-derived
  threshold/prior/pair flag is a feature/model/test path, and that production thresholds must be
  refit per fold under E2 with reciprocity only from predicted probabilities (E3).
- The B4 report's §12 now **cross-references** the central entry instead of duplicating it.

## 3. Candidate/ping dedup (review W3)

- Before the pair join the candidate SQL now: (1) collapses exact `(ship_id, ts)` duplicates,
  then (2) keeps **one deterministic representative per `(ship_id, 10-min bucket)`** ordered by
  `(ts, lat, lon)`. So each `(pair, bucket)` contributes exactly one row.
- `n_ping_pairs` replaced by **`n_pair_buckets`** (unique pair-buckets); `shared_slow_s` is now
  `n_slow_buckets · 600 s` (also exposed as `n_slow_buckets`); all episode percentiles are per
  unique pair-bucket.
- Report §1 + E7 wording corrected accordingly.

## 4. Min-duration wording (review W4)

- Code `dur = (hi-lo)*600 + 600` yields 600 s for a single bucket. Report now states the rule as
  **"≥ 1 bucket (600 s = 10 min)"** and notes `duration_s` p10 = 600 s. Code and report agree.

## 5. Draught-delta claim (review W5)

- Confirmed: within-episode `a_draught_delta` / `b_draught_delta` p50 = **0.0 m** (draught is
  constant within a track) — the previous "1.0 m" claim is removed.
- Added a real **`partner_draught_diff_m`** column (|mean_a_draught − mean_b_draught|):
  p50 = **3.1 m** (fuel_transfer), **3.4 m** (catch_transshipment), **0.7 m** (rescue_assist).
  The report now reports 0.0 m for the within-ship delta and the partner difference as the
  meaningful separator.

## 6. E6 wording (review N1)

- Sentinels are **not** used in detection: candidate SQL filters only on `sog ≤ 10 kn`, and
  `a_nav2_frac`/`b_nav2_frac` test `nav_status == 2`. `heading`/`rot` are carried but unused for
  kinematics. Report E6 row rewritten to say this accurately instead of "excluded".

## 7. Identity upper bound (review N2)

- The 35.9 % stitch-gain rate is now labelled an **UPPER BOUND** (nearest-ship at post-jump time
  **without** the reciprocal dim/firmware check; true rate ≤ 35.9 %). "Recovered" 9.0 % marked as
  an upper bound too. Recipe text notes the reciprocal check is required for production.

## 8. Rescue-recall caveat (review N3)

- Added §10: `PAIR_SOG_FILTER = 10 kn` may exclude fast rescue/tow geometries and is a plausible
  cause of the low rescue recall (5/181). Also printed to the run log.

## 9. Determinism (review item 9)

- Episodes sorted by `(a_ship, b_ship, t_start)` before writing; per-bucket rows sorted by
  `(bk, a_ts, b_ts)` before metric aggregation so float sums are order-stable; value-counts
  printed deterministically (`(-count, value)`); identity stitch sorted by `a_ship`; the
  wall-clock runtime line is no longer written to the tracked `.txt`.
- **Verified:** two consecutive `uv run` executions produce **byte-identical**
  `b4_episodes_full.csv`, `b4_episodes_diagnostic_full.csv`, and `b4_output_full.txt` (`diff -q`
  clean for all three).

## 10. Regenerated numbers (full run)

```
thr=5.0km episodes=17,741  pairs=11,063
thr=1.0km episodes= 1,940  pairs= 1,046
thr=0.5km episodes= 1,197  pairs=   397
thr=0.2km episodes=   940  pairs=   183
```
Coverage lift vs 7.8 % background: fuel_transfer **3.45×**, catch_transshipment **3.69×**,
rescue_assist **2.90×**, identity_swap 0.98× (correctly ≈ background).

## 11. INDEX

- Added B4_FIX spec/report rows, the label-free vs diagnostic episode-file rows (with the
  A3/A4 do-not-import warning), and the W-B4-1 waiver row.

## 12. E1–E10 audit (this task)

| gate | status | how |
|---|---|---|
| E1 as-of | respected | pings only; no side-table joins |
| E2 nested cross-fitting | informed | recipes DIAGNOSTIC; refit per fold |
| E3 pair-label discipline | respected | labels never a feature; no submission |
| E4 reproducibility | **strengthened** | deterministic sort + two byte-identical runs |
| E5 Kaggle privacy | honoured | no token, no upload |
| E6 sentinel masking | accurate wording | sentinels not consumed; nav2 tested via `nav_status==2` |
| E7 duplicate aggregation | **applied** | (ship_id,ts) + per-bucket dedup before join |
| E8 balanced weights | n/a | no model |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | label-free detector; W-B4-1 recorded centrally |

## 13. Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## What is left

B4-FIX complete. Next: A3 single-ship features (sea-relative, no raw coords/IDs), then A4
encounter graph using the **label-free** `b4_episodes_full.csv` as the pair source; production
pair thresholds refit per fold under E2.
