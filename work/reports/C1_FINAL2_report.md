# C1-FINAL2 — last documentation corrections

Task: C1-FINAL2. Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`.
Seed policy: SEED=20261210 everywhere, never 42/0.
Status: **succeeded** — documentation only; no labels opened, no analysis, no data changes.

---

## 1. INDEX — C1_FINAL_REVIEW_spec row (item 1)

Added to `work/INDEX.md` (C1/C1-FIX/C1-FINAL artifacts table):

| row | path |
|---|---|
| C1-FINAL review spec | `work/specs/C1_FINAL_REVIEW_spec.md` |

Also added the C1-FINAL2 task-spec / review-spec / report rows alongside it.

## 2. MANDATORY_SPEC_BLOCK — owner-guard clarification (item 2)

Rewrote the `E2 owner guard` line so it cannot be misread as authorising the unsafe
forced-owner variant. It now states:

- **Binding default:** the capped primary folds (`work/reports/c1_folds_primary.csv`) plus
  owner-feature masking via `work/reports/c1_owner_fold_guard.csv`.
- Ships in the guard file (182 multi-fold owners, 15,605 / 25,000 = **62.4 %**) **must not** use
  owner-derived features by default.
- The forced-owner variant (`work/reports/c1_folds_primary_forcedowner.csv`) is
  **COMPARISON-ONLY and CURRENTLY UNSAFE** (one 22,125-ship component; min class-per-fold 1;
  `identity_swap` and `rescue_assist` below 8 in some folds). Any alternative fold variant must
  be **demonstrated SAFE before use**; merely comparing it does **not** authorise modelling on it.

Consistency: `work/docs/DARKFLEET_PLAN_v2.md` updated to the same wording
("COMPARISON-ONLY and CURRENTLY UNSAFE … must be demonstrated SAFE … merely comparing it does not
authorise modelling on it"). `work/reports/C1_report.md` §5b already matched this meaning.

## 3. starter_notebook.ipynb — boilerplate comment (item 3, optional)

Added a code-level comment to the `random_state=0` split cell:

```
# PROVIDED CHALLENGE BOILERPLATE (not project pipeline code). random_state=0 is NOT reusable; project seed is 20261210.
```

Behaviour unchanged; notebook remains **valid JSON** (8 cells; verified with `json.load`).

## 4. Commit

Committed with clean `git status --short` (wake files remain gitignored).

## E1–E10 audit (documentation-only task)

| gate | status | note |
|---|---|---|
| E1 as-of | n/a | docs only |
| E2 nested CV | documented | owner-guard clarified: capped primary + guard masking = binding default; forced-owner = comparison-only / currently unsafe |
| E3 pair-label | respected | no data touched |
| E4 reproducibility | respected | notebook JSON valid; no data files changed |
| E5 Kaggle | honoured | no token, no external data |
| E6/E7/E8/E9 | n/a | no analysis/model/submission |
| E10 | this report | no label file opened |

## Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline.

## Files changed

- `work/INDEX.md` — added C1_FINAL_REVIEW_spec + C1-FINAL2 rows.
- `work/docs/MANDATORY_SPEC_BLOCK.md` — E2 owner-guard clarified (binding default vs comparison-only unsafe variant).
- `work/docs/DARKFLEET_PLAN_v2.md` — matched the "COMPARISON-ONLY / CURRENTLY UNSAFE" wording.
- `starter_notebook.ipynb` — added boilerplate comment to `random_state=0` cell (JSON valid).
- `.gitignore` — widened the wake pattern to `work/specs/*_wake*.md` (covers `*_wake_retry.md`).
  This is the **only** change in that file for this task.

> **Correction (C2).** An earlier draft of this section also claimed "stray `-l` removed" in this
> commit. That was wrong: the stray `-l` file was already absent before this commit (A2-FIX had
> removed it), so no `-l` deletion happened here. Corrected in the C2 commit
> (`work/reports/C2_report.md` §9).
