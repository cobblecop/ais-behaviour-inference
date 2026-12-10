# C1-FINAL — close the remaining C1-FIX review items

Task: `task_928867abc31b` / dispatch `ctx_0004e2ad30d8`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Seed: **SEED=20261210** everywhere (never 42 or 0)
Status: **succeeded**.

> Labels remain TRAIN-only for fold stratification (W-C1-1); no label column in any fold/guard
> file; no label-derived feature/model/test path; the diagnostic label-tagged episode file is
> never imported; no data file modified (MD5s match A1 baseline); no model training, no submission.

---

## 1. B3_report §3 current-methodology seed (W1)

The **current-code** description was still showing `random_state=42`. Fixed to the actual code:
- `Seeded **5-fold StratifiedKFold** (seed 20261210; mean ± std over folds), LightGBM with
  \`random_state=20261210, deterministic=True, force_row_wise=True\``.
- The top **historical-seed note** is kept for old outputs only (it explicitly says pre-C1-FIX
  numbers used 42/0). No active `42` remains in the B3 report.

## 2. INDEX (W2)

Added rows for `work/specs/C1_FIX_REVIEW_spec.md`, `work/specs/C1_FINAL_spec.md`,
`work/reports/C1_FINAL_report.md`, and `work/reports/c1_folds_primary_forcedowner.csv`.

## 3. MANDATORY_SPEC_BLOCK owner-guard line (N2)

Added a binding line to `work/docs/MANDATORY_SPEC_BLOCK.md` (inherited by every downstream spec):

> **E2 owner guard:** ships in `work/reports/c1_owner_fold_guard.csv` (182 multi-fold owners,
> 15,605 / 25,000 = 62.4 % of train ships) MUST NOT use owner-derived features (owner fleet size,
> owner mean registry changes, owner type entropy, shell-owner flags, any owner-fleet aggregate)
> unless a forced-owner fold variant (`c1_folds_primary_forcedowner.csv`) is used and compared.

The `DARKFLEET_PLAN_v2.md` and `C1_report.md` policies are kept consistent with this wording.

## 4. Owner-guard footprint + forced-owner variant (N2)

- **Footprint:** the guard covers **15,605 / 25,000 = 62.4 %** of train ships, so owner-family
  features are usable on only ~**37.6 %** of ships under the capped primary folds. Practical
  guidance: treat owner features as low-coverage and mask them via the guard by default.
- **Forced-owner sensitivity variant** `c1_folds_primary_forcedowner.csv` (SEED=20261210,
  label-free `ship_id,fold,split_type`): unioning **all** owner-mates with **no cap** gives
  **2,863 components, max size 22,125** (a single giant component via transitive closure of
  owner+encounter links), 1 component >100.

  Its 5-fold class counts are **unsafe**:

  | fold | ships | identity_swap | rescue_assist |
  |---|---:|---:|---:|
  | f0 | 719 | 2 | 2 |
  | f1 | 719 | 2 | 3 |
  | f2 | **22,125** | 71 | 88 |
  | f3 | 719 | 1 | 2 |
  | f4 | 718 | 2 | 2 |

  min class-per-fold = **1**; classes <8 in a fold = **2** (`identity_swap`, `rescue_assist`).
  No encounter pair is split and no owner spans folds, but one fold swallows ~88 % of ships and
  the two rarest classes collapse below the ≥8 floor.

- **Decision:** E2 **keeps the capped primary folds** (`c1_folds_primary.csv`, unchanged,
  byte-identical) and **masks owner features via the guard**. The forced-owner file is published
  for transparency/comparison only.

## 5. starter_notebook.ipynb (N1)

Added a **top markdown note** (behavior otherwise unchanged): it is **provided challenge
boilerplate**, not project pipeline code, not to be used for folds/models/submissions, and its
`random_state=0` is **not reusable**; the project seed is **20261210**. Notebook remains valid JSON.

## 6. a2_part5b_adv.py ROOT path (N3)

Replaced the hard-coded `WS="…Hack4Hack - ML Challenge 2"` with
`ROOT = Path(__file__).resolve().parents[2]` (`WS = str(ROOT)`) and the output write with
`open(ROOT / "work/reports/a2_part5b_output.txt", ...)`. Re-ran: output is **byte-identical** to
the previously-committed version and across two runs.

## 7. Determinism

Two consecutive runs byte-identical for:
- `c1_folds_primary.csv`, `c1_folds_region.csv`, `c1_folds_temporal.csv`,
  `c1_owner_fold_guard.csv`, **`c1_folds_primary_forcedowner.csv`**, `c1_output.txt`
- `a2_part5b_output.txt`
- (`b3_domain_shift_output.txt` was already verified byte-identical in C1-FIX and unchanged here.)

## 8. E1–E10 audit

| gate | status | how |
|---|---|---|
| E1 as-of | respected | fold design + provided-boilerplate note + path fix only; no side-table value |
| E2 nested cross-fitting | **delivered + guarded + variant-compared** | capped primary folds; owner guard 62.4 %; forced-owner variant built and shown unsafe |
| E3 pair-label discipline | respected | 0 pairs split in primary; forced-owner 0 pairs split |
| E4 reproducibility | extended | seed 20261210; two byte-identical runs incl. variant |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | n/a | fold/seed/doc work only |
| E7 duplicate aggregation | n/a here | inherits B4 dedup |
| E8 balanced weights | n/a | no model |
| E9 no sample_submission/LB | honoured | never opened |
| E10 audit log | this table | W-C1-1 in `work/audit/E10_waivers.md` |

## 9. Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## 10. What is left

C1/C1-FIX/C1-FINAL are closed. E2 consumes `c1_folds_primary.csv` and joins
`c1_owner_fold_guard.csv` to mask owner-derived features for the 182 multi-fold owners (62.4 % of
ships); owner-heavy experiments may run the forced-owner variant for comparison only. Next:
A3 single-ship features, then A4 encounter graph.
