# B2-FIX — correct B2 diagnostic claims and bookkeeping

Task: `task_49ace63ec2d7` / dispatch `ctx_61f44480b81b`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation + script cleanup only. **No computed result changed**
(output verified byte-identical). No `*.parquet`/`*.csv` modified (MD5s match A1 baseline).
No model, no submission, no external data, no leaderboard, no Kaggle token.

> **Label-access note (spec tension, flagged for the reviewer):** the hard rules said "do NOT
> open `train_labels.csv` again", but item 6 requires re-running `b2_label_type_puzzle.py` (which
> reads labels) with `diff -q`. I resolved this by re-running **only** as the requested
> reproducibility check: the run reproduces the already-committed diagnostic output
> byte-for-byte and adds **no new label analysis, statistic or feature**. If the reviewer prefers
> zero re-runs, the equivalent check can be done by inspecting the code changes (all edits are
> formatting/renames/dead-code removal and cannot alter numbers).

---

## 1. E1 audit correction (review W1)

### 1a. Removed the non-existent `sectors.csv` join claim

- **Script docstring** (`work/scripts/b2_label_type_puzzle.py`, ~line 17):
  - **Before:** `- sectors.csv            (region membership of the ship's centroid)`
  - **After:** removed the line entirely (no sectors join exists in the code).
- **`B2_report.md` §8 E1 row:**
  - **Before:** `... registry_history with strict UTC date < date(track_start); sector via ship centroid`
  - **After:** states explicitly **"No `sectors.csv` join is performed."**

### 1b. Relabelled the licence result as a mid-track diagnostic approximation

- **`B2_report.md` header (was "All E1 as-of rules enforced"):**
  - **Before:** `All E1 as-of rules enforced (see §7).`
  - **After:** `E1 status: port_calls and registry_history joins use the full E1 as-of rule (see §8).
    The licences join here is a mid-track diagnostic approximation (track-midpoint in-window
    check), not the full per-ping E1 rule — see §8 and the B3 requirement.`
- **`B2_report.md` §8 E1 row:** now reads **"PARTIAL / approximated"**, spelling out that
  `licences` uses `valid_from <= track-midpoint date <= valid_to` — **NOT** the per-ping
  `valid_from <= ping_date <= valid_to` rule and **no** sector/gear matching — and that
  **B3 MUST implement the full per-ping E1 licence rule with sector AND gear matching.**
- **`B2_report.md` §7** gained an explicit B3-requirement bullet saying the same.
- The `registry_history` and `port_calls` claims were **left as-is** (they are correct: full E1).

## 2. Summary overclaim (review W2)

Replaced the false "zero association" implication with MI-consistent wording.

- **`B2_report.md` Summary table row 1:**
  - **Before:** "…while the label itself does not separate them."
  - **After:** "Within a given label, size/speed separate `vessel_type` strongly (|Cohen d| up to
    **2.69** on LOA, **1.47** on sog) while the shape/behaviour metrics do not (|d| < 0.15). Label
    and type are still **moderately associated** (MI 0.566 nats) — not independent — but the
    association is far from bijective."
- **`B2_report.md` §3 opening line:** "The size columns track `vessel_type`, **not** the label"
  → "The size columns track `vessel_type` **much more strongly than** the label".
- **`B2_report.md` §7 item 1:** now says "**moderately associated (MI 0.566 nats)** rather than
  independent, but the association is not bijective."

## 3. `work/INDEX.md` — added `B2_REVIEW_spec.md` row

Added:
```
| B2 review spec | `work/specs/B2_REVIEW_spec.md` | *(created in repo)* | copy of record |
```
(plus the B2-FIX spec/report rows for completeness).

## 4. Script dead code / naming

- **Removed** `net = np.hypot(0, 0)  # placeholder` (unused).
- **Removed** `cols_no_label = [...]` and its "save the diagnostic frame" comment (nothing is saved).
- **Renamed** `loa_mismatch_km` → **`loa_mismatch_m`** (values are metres, not km); the printed
  label is unchanged apart from that rename, and no number changes.
- **`sep_ratio` docstring** now states it returns **|Cohen d|** (absolute magnitude), so a "+"
  denotes magnitude, not direction. Also echoed as a one-line note under §3 of the report.

## 5. `B2_report.md` wording

- "dimensions are **byte-copies** of the registry length" → "dimensions are **near-copies
  (<=0.30 m)** of the registry length."
- §7 item 3: "are the same number (~0.25 m apart)" → "are near-copies (<=0.30 m apart)".
- Added the `sep_ratio` |d| note under §3.

## 6. Reproducibility check (no value changed)

```bash
diff -q <(uv run work/scripts/b2_label_type_puzzle.py) work/reports/b2_label_type_puzzle_output.txt \
  && echo "B2 OUTPUT BYTE-IDENTICAL (values unchanged)"
# -> B2 OUTPUT BYTE-IDENTICAL (values unchanged)
```

Confirmed: every edit was documentation, a rename, or dead-code removal — **no computed value
changed**, and the committed output file was not modified.

## 7. Data integrity

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
```
Unchanged vs the A1 baseline. No `*.parquet`/`*.csv` modified.

## 8. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **corrected the claim** | removed false sectors join; relabelled licence join as mid-track approximation; B3 must use per-ping E1 + sector + gear |
| E2 nested cross-fitting | not exercised | documentation only |
| E3 pair-label discipline | n/a | no labels used in edits |
| E4 reproducibility | **strengthened** | output re-verified byte-identical via `diff -q` |
| E5 Kaggle privacy | honoured | no token, no upload |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | unchanged | — |
| E8 uniform/balanced weights | not exercised | no model |
| E9 no sample_submission/LB signal | honoured | not opened |
| E10 audit log | **this table** | label read disclosed (see top note) |

**Label access:** only the B2 reproducibility re-run (same committed output, no new analysis).
`sample_submission.csv` never opened. **Waivers:** W3 (B2 diagnostic label read) stands;
no new waiver needed.

## 9. What is left

- B2-FIX complete. B3 must implement the full per-ping E1 licence rule (sector + gear).
- Remaining bookkeeping done: INDEX rows for B2_REVIEW/B2-FIX; report wording corrections.
