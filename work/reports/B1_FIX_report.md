# B1-FIX — correct B1 report inaccuracies

Task: `task_3dc61e083f5e` / dispatch `ctx_e23346d9e78b`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Documentation + one code comment only. No `train_labels.csv`, no label
statistic, no `sample_submission` label value, no leaderboard, no external data, no Kaggle token.
No `*.parquet`/`*.csv` modified (MD5s match A1 baseline). **B1 output values unchanged.**

Source of truth: `work/reports/b1_ping_quality_output.txt` (committed). Re-running
`uv run work/scripts/b1_ping_quality.py` after this task produced **byte-identical** output
(verified with `diff -q`).

---

## 1. TEST jitter row (`work/reports/B1_report.md` §2 table)

- **Before:** `| test | 27,631 | 0.0509 | 0.0278 | 0.211 | 1.217 |`
- **After:**  `| test | 27,293 | 0.0523 | 0.0285 | 0.2125 | 1.1596 |`

Verified against committed output line 232:
`step_km ALL n=27,293 median=0.0523 km MAD=0.0285 p95=0.2125 p99=1.1596`.

(Also normalised the train/unlabelled p95/p99 to 4 dp for table consistency — 0.2590/1.4911 and
0.2112/1.1471, matching output lines 44 and 138 exactly. Values unchanged, formatting only.)

## 2. TEST dt row (`work/reports/B1_report.md` §4 table)

- **Before:** `| test | 826 | 2559 | 7096 | 187,056 | 4.90% | ... |`
- **After:**  `| test | 830 | 2566 | 7122 | 181,469 | 4.93% | 0.41% | 0.12% | 0.04% | 0.00% |`

Verified against committed output line 249:
`ALL n=1,883,423 median=830s p90=2566s p99=7122s max=181469s | >1h=4.93% ...`.

(Unlabelled row left at 828/2559/7120/187,056/4.90% — already correct per line 155. The
"BB has a much fatter >1 h tail" bullet updated to `4.90–4.93 %` to cover both BB splits.)

## 3. Qualified the "S ~2× noisier than T" conclusion (`B1_report.md` §2)

- **Before:** *"Terrestrial T jitter is much tighter than satellite S … So position noise is
  receiver-dependent (~2× larger on S)."*
- **After:** *"Positional noise is receiver- AND tail-dependent — not a blanket ~2× factor."*
  Retains the median observation (train T 0.0442 vs S 0.0931; unlabelled T 0.0294 vs S 0.0612;
  test T 0.0305 vs S 0.0599) but adds that **train's T tail is much heavier** (T p95 **0.7588**
  vs S 0.2562; T p99 **1.7554** vs S 1.1573) and that **unlabelled/test flip at the tail**
  (T p95 0.0952/0.0972 < S 0.2193/0.2206). Advice changed to *"receiver-aware AND tail-aware
  normalisation, fitted per split/receiver, not a single 2× constant."*

Verified against output lines 45–46 (train), 139–140 (unlabelled), 233–234 (test).

## 4. Two factual ranges corrected (`B1_report.md` §1 and §4)

- **Anchorage share:** `~0.04–0.08 %` → **`0.04–0.11 %`** (train `R01` 0.04 %, unlabelled `R02`
  0.08 %, test `R02` **0.11 %**). Verified: output lines 22 / 116 / 210.
- **`msg_type=3` BB >1 h share:** `8.05 % / 21.67 %` → **`8.05 % in AS, 21.49–21.67 % in BB`**
  (unlabelled 21.67 %, test **21.49 %**). Verified: output lines 65 / 159 / 253.

## 5. Clarifying comment in `work/scripts/b1_ping_quality.py`

Added above the differing-payload query (no computed value changed):

> NOTE: this check inspects only 8 columns (lat, lon, sog, cog, heading, rot, receiver, rssi).
> That is sufficient because the full-row exact-duplicate group counts above are byte-for-byte
> equal to the (ship_id, ts) key-duplicate counts (44,931 / 31,404 / 18,796), so the "exact
> duplicates" conclusion does not depend on the 8-column subset.

## 6. `README.md` run commands

Added `uv run work/scripts/b1_ping_quality.py` alongside the existing `a2_part6` and
`check_utc_date_boundary` commands.

---

## Verification

- Durable check (no `/tmp` files):
  ```bash
  diff -q <(uv run work/scripts/b1_ping_quality.py) work/reports/b1_ping_quality_output.txt \
    && echo "OUTPUT BYTE-IDENTICAL (values unchanged)"
  ```
  → **identical** (script output unchanged).
- All corrected numbers re-read directly from `work/reports/b1_ping_quality_output.txt`.
- Data MD5s (unchanged vs A1 baseline):
  ```
  train_pings.parquet       92158e8ca63b833675ee09c5831e55fa
  unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a
  test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba
  ```

## E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | not touched | documentation only |
| E2 nested cross-fitting | not exercised | no model |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | **improved** | README documents the b1 run command; output re-verified byte-identical |
| E5 Kaggle privacy | honoured | no token, no upload |
| E6 sentinel masking | unchanged | — |
| E7 duplicate aggregation | **clarified** | script comment explains 8-column subset sufficiency |
| E8 uniform/balanced weights | not exercised | no model |
| E9 no sample_submission/LB signal | honoured | not opened |
| E10 audit log | **this table** | — |

**Label access:** `train_labels.csv` never opened; `sample_submission.csv` never opened.
**Waivers:** none new; B1 aggregates remain diagnostic-only per `work/audit/E10_waivers.md` W1.

## What is left

- B1/B1-FIX are complete; report now matches the committed output exactly.
- Next: **B2**. **A3 must not import** any B1 diagnostic aggregate.
