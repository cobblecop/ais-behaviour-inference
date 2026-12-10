# C1-FIX — seed policy closure, owner guard, circular region features, INDEX

Task: `task_092f7f6451fa` / dispatch `ctx_44910a916690`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Seed: **SEED=20261210** everywhere (never 42 or 0)
Status: **succeeded**.

> Labels remain train-only and are used only to stratify fold assignment (W-C1-1). No label
> column in any fold/guard file; no label-derived feature/model/test path; the diagnostic
> label-tagged episode file is never imported; no data file modified (MD5s match A1 baseline);
> no model training, no submission.

---

## 1. Owner leakage guard (W2)

- New **tracked, label-free** file `work/reports/c1_owner_fold_guard.csv` (`ship_id, owner_id,
  fold`) listing the **182 multi-fold owners** and their **15,605** ships (emitted by
  `c1_make_folds.py`, byte-stable).
- Binding E2 policy added to `work/docs/DARKFLEET_PLAN_v2.md` **and** `C1_report.md` §5b:
  **owner-derived features MUST NOT be used** for any ship in the guard file — owner fleet size,
  owner mean registry-change counts, owner type entropy, shell-owner flags, or any owner-fleet
  aggregate — because such a feature computed over a fold-straddling owner leaks validation ships
  into training via owner-mates. If owner features are needed for those ships, E2 must instead run
  an alternative fold variant forcing all owner-mates into one (larger) component and compare.
- **Existing validated primary folds are unchanged** (verified: `c1_folds_primary.csv` is
  byte-identical to the pre-C1-FIX committed version; 5×5,000 folds, 0 pairs split, min 15/class).

## 2. Seed policy closure (W1)

- `work/scripts/b3_domain_shift.py`: `random_state=42` (LGBM) and `seed=42` (both `cv_auc` calls)
  → **20261210**. Re-ran **twice → stdout byte-identical**; regenerated
  `work/reports/b3_domain_shift_output.txt`; updated `B3_report.md` numbers/driver lists:
  - all-features 5-fold AUC **1.0000 ± 0.0000**
  - geography-blind **0.9996 ± 0.0001** (was 0.0000)
  - unlabelled-vs-test contrast **0.4985 ± 0.0037** (was 0.5051 ± 0.0032)
  - driver ordering refreshed to the reseeded importances.
- `work/scripts/a2_part5b_adv.py`: `random_state=0` → **20261210**; also added
  `random_state=20261210, deterministic=True, force_row_wise=True` to its LightGBM and
  `ORDER BY ship_id` to its three queries so it is now **byte-identical across two runs**
  (AUC 0.9326, unchanged to 3 dp).
- **Historical-seed notes** added to `B3_report.md`, `B3_FIX_report.md`, `B3_FIX_spec.md`,
  `B3_FIX_REVIEW_spec.md`: historical outputs used seed 42 (B3) / 0 (A2-5b), superseded by
  20261210.
- Project seed policy (20261210) is already the binding line in `MANDATORY_SPEC_BLOCK.md` and
  `DARKFLEET_PLAN_v2.md`.

## 3. Circular current direction (W3)

- Region clustering features changed from linear `curdir_mean` to **circular**
  `cur_dir_sin = mean(sin(rad current_dir))` and `cur_dir_cos = mean(cos(rad current_dir))`
  (a linear mean of degrees is meaningless across the 0/360 wrap).
- Regenerated `c1_folds_region.csv`; new cluster sizes c0:5835, c1:6068, c2:2954, c3:4781,
  c4:5362. **Primary folds unchanged**; region/temporal files still label-free and deterministic.

## 4. INDEX (W4)

Added rows for `C1_spec.md`, `C1_REVIEW_spec.md`, `C1_FIX_spec.md`, `C1_report.md`,
`C1_FIX_report.md`, `c1_make_folds.py`, `c1_output.txt`, the three fold CSVs (tracked label-free
deliverables) and `c1_owner_fold_guard.csv`.

## 5. W-C1-1 note + OOD caveats

- C1 report now states the per-fold class-count table is an **audit-only** label statistic, not a
  fold file or feature path.
- Added the **temporal-straddle caveat** (midpoint assignment; a track crossing 2026-08-10 is
  placed wholly on one side by midpoint, so a few pings can leak across the boundary; splits 7
  pairs by time).
- Added the **region/temporal OOD stress-test note** (they intentionally split some encounter
  pairs — region 502, temporal 7 — because they model unseen-geography / unseen-time
  generalisation; never the primary split).

## 6. Determinism

Two consecutive runs of **both** `c1_make_folds.py` and `b3_domain_shift.py` are byte-identical:
- `c1_folds_primary.csv`, `c1_folds_region.csv`, `c1_folds_temporal.csv`,
  `c1_owner_fold_guard.csv`, `c1_output.txt` — all identical across 2 runs.
- `b3_domain_shift_output.txt` — identical across 2 runs.
- `a2_part5b_output.txt` — identical across 2 runs (after determinism flags + ORDER BY).

## 7. E1–E10 audit

| gate | status | how |
|---|---|---|
| E1 as-of | respected | fold design + reseeded diagnostics only; no side-table value used |
| E2 nested cross-fitting | **delivered + guarded** | folds from C1; owner guard forbids owner features for 182 multi-fold owners |
| E3 pair-label discipline | respected | 0 encounter pairs split in primary; OOD splits documented |
| E4 reproducibility | **strengthened** | seed 20261210 everywhere; two byte-identical runs of C1/A2-5b/B3 |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | n/a | fold/seed work only |
| E7 duplicate aggregation | n/a here | inherits B4 dedup |
| E8 balanced weights | n/a | no model |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | W-C1-1 in `work/audit/E10_waivers.md` |

## 8. Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## 9. What is left

Seed policy is now closed project-wide (no active seed-42/0 in C1/A2-5b/B3). E2 must consume
`c1_folds_primary.csv` and join `c1_owner_fold_guard.csv` to mask owner-derived features for the
182 multi-fold owners. Next workstream: A3 single-ship features, then A4 encounter graph.
