# B3-FIX — deterministic discriminator + report corrections

> **Seed history note.** Numbers/values in this document that were produced before C1-FIX used the historical seed 42 (B3) or 0 (A2 part 5b). They are **superseded by the binding project seed 20261210**; the currently-committed B3 output and this report's AUC figures were regenerated at seed 20261210 (see `work/reports/C1_FIX_report.md`). Treat any residual '42' mention as historical context only.

Task: `task_b9eafdd1c293` / dispatch `ctx_4131b44ae378`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Script determinism + documentation only.

> **Still LABEL-FREE.** No `train_labels.csv`, no `sample_submission.csv`, no label statistic,
> no label-derived artifact. No `*.parquet`/`*.csv` modified (MD5s match A1 baseline). The
> discriminator remains diagnostic-only (no write path; never a model feature or prediction).

---

## 1. Deterministic, 5-fold discriminator (review W1)

**Before:** a single 70/30 `train_test_split`, default LightGBM (no `deterministic`), one run's
exact AUC and importances.

**After:**
- LightGBM params: `random_state=42, deterministic=True, force_row_wise=True, n_jobs=6`.
- Evaluation: `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`;
  report **mean ± std** AUC and **mean-over-folds** importances.
- Row order made deterministic with `sort_values("ship_id")` (duckdb group-by order was not
  guaranteed and made the BB-vs-BB contrast wobble before this).

**Stability:** two consecutive `uv run work/scripts/b3_domain_shift.py` executions produced
**byte-identical** output (`diff` empty).

Stable numbers:
```
5-fold adversarial AUC (AS vs BB)                = 1.0000 +/- 0.0000
GEOGRAPHY-BLIND 5-fold AUC (raw lat/lon removed) = 0.9996 +/- 0.0000
contrast: unlabelled vs test (both BB)           = 0.5051 +/- 0.0032
```
Headline conclusion unchanged: near-perfect AS↔BB separability; the two BB pools are
indistinguishable (≈ chance).

## CV-choice documentation (added to B3 report §3)

Documented that plain seeded `StratifiedKFold` is correct for this **domain** diagnostic (one row
per ship; the AS-vs-BB target has no cross-row group structure; ship sets are pairwise disjoint so
no group leakage is possible), while **`StratifiedGroupKFold` is reserved for E2/E3 behaviour
modelling**, where encounter pairs/components must stay in one fold.

## 2. `nav15_share` correction (review W2)

- **Before:** `nav15_share` listed among "stable" sentinels (KS ≤ 0.05).
- **After:** its true **KS = 0.113** is stated; it is **removed from the stable list** and
  flagged to be **relativised (per-sea rank) or masked**. `heading511_share` (0.050) and
  `rotm128_share` (0.045) remain stable.

## 3. A2/B1 reconciliation (review W3 — new report subsection)

| quantity | A2 | B1 | B3 | why different |
|---|---|---|---|---|
| AUC | 0.932 | — | 1.0000 / 0.9996 | B3 adds cadence/gap features + seeded 5-fold split |
| S share | 62.8→68.2 % | — | T_share 0.391→0.332 (S 0.609→0.668) | pooled per-ping vs per-ship unweighted |
| median dt | 980/1386 s | 710/828 s | 861/1030 s | different aggregation (unweighted per-ship medians) |

These are **feature-set** and **aggregation-weighting** differences, not contradictions.

## 4. Bookkeeping (review N1/N2/N3)

- **`work/INDEX.md`:** added `B3_REVIEW_spec.md` row (plus `B3_FIX` rows).
- **`vtype_code`/`flag_code`:** now built from a single **GLOBAL** category ordering over the
  full `vessels.csv` (identical codes across splits), and the report states they are **arbitrary
  categorical codes, not numeric features** (use one-hot/target-encoding downstream).
- **Temporal holdout restated:** ≈ **2026-08-10..2026-08-30** (last 3 weeks of AS; train ≤
  2026-08-10, validate 2026-08-10..08-30).
- **Masked-column note:** the `heading_v` / `rot_v` / `nav_v` columns exist solely for **E6
  compliance** and are used only to compute the sentinel-*share* features.

## 5. Dead code removed

- Removed the unused `q = f"""..."""` query (the expensive lateral-join draft that was never
  used) and the no-op `con.close() if False else None`.
- Verified with `ast.parse` and by running the script end-to-end (exit 0).

## 6. Reproducibility verification

- Ran the script twice; `diff` of the two outputs is **empty** → results are stable within the
  seeded CV.
- Regenerated `work/reports/b3_domain_shift_output.txt` from the final script.

## Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | unchanged | no side-table joins added |
| E2 nested cross-fitting | **documented** | CV-choice note: StratifiedKFold for domain diagnostic, StratifiedGroupKFold for E2/E3 |
| E3 pair-label discipline | n/a | no labels, no encounter graph |
| E4 reproducibility | **strengthened** | deterministic LGBM + seeded 5-fold; two runs byte-identical |
| E5 Kaggle privacy | honoured | no token |
| E6 sentinel masking | **documented** | masked columns exist only for sentinel-share features; nav15_share flagged unstable |
| E7 duplicate aggregation | unchanged | n_raw/n_dedup retained |
| E8 uniform/balanced weights | not exercised | no behaviour model |
| E9 no sample_submission/LB signal | **honoured** | never opened |
| E10 audit log | **this table** | label-free throughout |

**Label access:** none. **Waivers:** none needed.

## What is left

- B3-FIX complete. B3 numbers/report now deterministic and corrected.
- Next: A3 feature groups 1–5,7 — sea-relative features, no raw coords/IDs, per-ping E1 licence
  rule, and every feature set gated on a geography-blind adversarial AUC well below ~1.0.
