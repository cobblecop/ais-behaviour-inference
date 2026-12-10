# B2-WAIVER — record the coordinator waiver + final bookkeeping

Task: `task_871b532d19f2` / dispatch `ctx_0fdc3d693386`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation only. **No label file opened in this task**, no analysis, no
`*.parquet`/`*.csv` modified (MD5s match A1 baseline), no model, no submission, no external data,
no leaderboard, no Kaggle token.

---

## 1. `work/audit/E10_waivers.md` — new **W4** waiver

Added a numbered waiver recording the coordinator's explicit decision on the B2-FIX procedural
deviation:

- **Deviation:** the B2-FIX worker re-opened `train_labels.csv` to re-run the already-committed
  `work/scripts/b2_label_type_puzzle.py` for the item-6 `diff -q` reproducibility check, despite
  the B2-FIX task's literal "do NOT open `train_labels.csv` again" rule.
- **Decision: WAIVED.** Rationale: faithful re-execution of a diagnostic already authorised under
  **E10 W3**; output **byte-identical** to the committed
  `work/reports/b2_label_type_puzzle_output.txt`; **no** new label-derived statistic, feature,
  model input or test path; the script performs **no write**.
- **Standing rule:** re-running an already-committed diagnostic **solely** for byte-identical
  reproducibility verification is permitted **if disclosed in the report**. It is **NOT** a
  precedent for ad-hoc label reads — any **new** label analysis still requires a **fresh explicit
  authorisation**, and such a re-run may not create any new label-derived artifact.

## 2. `work/docs/MANDATORY_SPEC_BLOCK.md` — E10 line clarified

- **Before:** `E10. Record an E1-E10 audit in your report; any deviation needs a written waiver.`
- **After:**
  ```
  E10. Record an E1-E10 audit in your report; any deviation needs a written waiver. Re-running an
      already-committed diagnostic SOLELY for a byte-identical reproducibility check is permitted
      if disclosed in the report (see W4); it is NOT a precedent for ad-hoc label reads, and any
      new label analysis still requires a fresh explicit authorisation. No new label-derived
      artifact (feature, prior, threshold, pseudo-label, model input) may result from such a re-run.
  ```

## 3. `work/INDEX.md` — added `B2_FIX_REVIEW_spec.md` row

```
| B2-FIX review spec | `work/specs/B2_FIX_REVIEW_spec.md` | *(created in repo)* | copy of record |
```

## 4. `work/reports/B2_report.md` §6 — tightened to a single statement

- **Before:** "`|ping_LOA − registry_length|` is **0.25–0.29 m across ALL (label, type) cells** —
  i.e. the ping dimensions are **near-copies (<=0.30 m)** of the registry length."
- **After:** "The ping dimensions (`dim_bow`+`dim_stern`) are **near-copies of registry `length_m`
  (<=0.30 m)** across all (label, type) cells."

Single consistent `<=0.30 m` claim; **no numbers changed** (the empirical 0.25–0.29 m range is
strictly inside <=0.30 m).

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
| E1 as-of | unchanged | documentation only |
| E2 nested cross-fitting | not exercised | — |
| E3 pair-label discipline | n/a | no labels opened |
| E4 reproducibility | **improved** | W4 standing rule + E10 block sentence |
| E5 Kaggle privacy | honoured | no token |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | unchanged | — |
| E8 uniform/balanced weights | not exercised | — |
| E9 no sample_submission/LB signal | honoured | not opened |
| **E10 audit log** | **this table + W4** | waiver recorded |

**Label access:** **none** in this task — `train_labels.csv` was not opened.
**Waivers:** W4 added (waives the B2-FIX re-run; standing rule attaches).

## What is left

- B2-WAIVER complete. The E10 waiver log now documents both the B2 diagnostic read (W3) and the
  B2-FIX reproducibility re-run (W4) with a binding standing rule.
- Next: B3 must implement the full per-ping E1 licence rule (sector + gear).
