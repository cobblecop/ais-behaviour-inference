# B1 — Ping-level data quality & physics audit

Task: `task_171afd6f63cf` / dispatch `ctx_0f4a2b334294`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**. Read-only, label-free, diagnostic only. No `train_labels.csv`, no
label statistic, no `sample_submission` label values, no leaderboard, no external data, no
Kaggle token. No `*.parquet`/`*.csv` modified (MD5s match A1 baseline). No production features,
no model, no submission, no A2 diagnostic aggregates imported.

Script: `work/scripts/b1_ping_quality.py` → raw output `work/reports/b1_ping_quality_output.txt`.

---

## Summary of findings (per split)

### 1. Missingness & placeholders — none hiding
- **Zero nulls in every column** in all three splits (all 25 columns). All missingness is
  sentinel-encoded, so **E6 masking is the only missing-data mechanism**.
- Sentinels are stable: `heading=511` 5.00 / 4.97 / 4.99 %, `rot=-128` 14.51 / 14.50 / 14.51 %,
  `nav_status=15` 0.60 / 0.61 / 0.59 % (train / unlabelled / test).
- **No placeholder text anywhere:** `destination` has 0 blank/null and 0 `UNKNOWN`/`ORDERS`/`NA`
  values. `destination` is 6 ports + 1 anchorage (`P01–P06`+`R01` in AS; `P11–P16`+`R02` in BB)
  with the anchorage at **0.04–0.11 %** (train `R01` 0.04 %, unlabelled `R02` 0.08 %, test `R02` 0.11 %).
- Categorical sets are small and clean: `receiver` {S,T}, `ais_class` {A,B}, `msg_type` {1,18,3},
  `firmware` {v2.1,v3.0,v3.4,v4.0}. **No unknown/blank categories to handle.**

### 2. GPS jitter / positional noise — sub-100 m, and receivers differ
Near-stationary step distance (sog<0.5 kn, 1 s ≤ dt ≤ 600 s), robust stats (km):

| split | n | median | MAD | p95 | p99 |
|---|---:|---:|---:|---:|---:|
| train | 54,418 | 0.0848 | 0.0470 | 0.2590 | 1.4911 |
| unlabelled | 46,204 | 0.0523 | 0.0289 | 0.2112 | 1.1471 |
| test | 27,293 | 0.0523 | 0.0285 | 0.2125 | 1.1596 |

- **Positional noise is receiver- AND tail-dependent — not a blanket ~2× factor.** At the
  **median**, terrestrial T is tighter than satellite S in every split (train T 0.0442 vs S
  0.0931 km; unlabelled T 0.0294 vs S 0.0612; test T 0.0305 vs S 0.0599). **But in train the T
  tail is far heavier**: T p95 **0.7588** vs S 0.2562, T p99 **1.7554** vs S 1.1573 km. In
  unlabelled/test the ordering flips at the tail — T p95 (0.0952 / 0.0972) is *lower* than S
  (0.2193 / 0.2206). So any jitter/straightness threshold must be **receiver-aware and
  tail-aware**, fitted per split/receiver, not corrected by a single 2× constant.
- AIS class B (`msg_type=18`) is slightly noisier than class A at the p99 tail.
- **sog-vs-haversine agreement is good**: median |implied_kn − sog| = 0.38 / 0.35 / 0.35 kn;
  only **0.33 / 0.76 / 0.75 %** of moving pings disagree by >5 kn (train/unlabelled/test).
- **Implausible jumps (>30 kn implied): 0.112 / 0.169 / 0.158 %** of steps — a small but real
  tail worth flagging as a possible spoofing/teleport diagnostic (report-only).
- *(Bug fixed during this task: the first draft computed implied speed as km/h; corrected to
  knots with the 1.852 factor. The 48% "disagreement" it initially reported was that unit
  error, now 0.33–0.76 %. Recorded here for honesty.)*

### 3. Duplicate structure — exactly the same story as A2, clarified
| split | rows | (ship_id,ts) dup groups | rows involved | excess rows | differing payload |
|---|---:|---:|---:|---:|---:|
| train | 4,538,039 | 44,931 | 89,862 (1.980%) | 44,931 (0.990%) | **0** |
| unlabelled | 3,171,783 | 31,404 | 62,808 (1.980%) | 31,404 (0.990%) | **0** |
| test | 1,898,423 | 18,796 | 37,592 (1.980%) | 18,796 (0.990%) | **0** |

- **Reconciliation with A2:** A2's "0.99 %" is the **excess-rows** share (rows to drop); B1's
  "1.980 %" is the **rows-involved** share. They differ by exactly the factor 2 because every
  duplicate group has multiplicity 2. Both are the same 44,931 / 31,404 / 18,796 exact pairs.
  No conflict — different denominators.
- **Zero groups have a differing payload**, so deterministic dedup on `(ship_id, ts)` is safe
  and lossless (E7 confirmed a third time).
- Duplicates skew toward satellite: train S=56,444 involved rows vs T=33,418.

### 4. Timestamp intervals — cadence ~12 min, long gaps are rare and coverage-driven
Steps dt (s), all pings:

| split | median | p90 | p99 | max | >1 h | >3 h | >6 h | >12 h | >24 h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 710 | 1470 | 3095 | 167,076 | 0.66% | 0.14% | 0.07% | 0.03% | 0.00% |
| unlabelled | 828 | 2559 | 7120 | 187,056 | 4.90% | 0.41% | 0.12% | 0.04% | 0.00% |
| test | 830 | 2566 | 7122 | 181,469 | 4.93% | 0.41% | 0.12% | 0.04% | 0.00% |

- **BB (unlabelled/test) has a much fatter >1 h tail (4.90–4.93 % vs 0.66 % in AS)** — consistent
  with A2's finding that BB has ~30 % fewer pings/ship and worse coverage. This is a
  **coverage** difference, not a behaviour difference, and reinforces the need for the
  per-sea reception-density feature.
- **`msg_type=3` is a slow channel**: median dt 1605 s (AS), 1759 s (unlabelled), 1765 s
  (test); >1 h share is 8.05 % in AS and **21.49–21.67 %** in BB (unlabelled 21.67 %, test 21.49 %).
  It is a static-ish class-B/position report channel, so it must not be mixed into cadence
  features without a msg_type split.
- receivers T vs S differ only modestly (T slightly longer gaps than S).

### 5. rssi physics — clean, physically consistent, with a small offshore anomaly
| split | rssi T mean | rssi S mean | corr(rssi_T, dist_shore) | T offshore>200km & rssi>-70 |
|---|---:|---:|---:|---:|
| train | −66.1 | −104.0 | **−0.840** | 0.044 % |
| unlabelled | −66.8 | −104.0 | **−0.805** | 0.098 % |
| test | −66.8 | −104.0 | **−0.815** | 0.085 % |

- **Strong negative rssi_T↔dist_shore correlation (−0.80 to −0.84)** — exactly what a
  terrestrial network should show. Median rssi_T degrades cleanly with distance:
  ~−61 dBm at 0–25 km → −73 at 25–50 → −81 at 50–100 km.
- **Satellite rssi is a tight constant** (median −104.0, p5/p95 −108.9/−99.1) across *all*
  splits — S carries almost no distance signal, so rssi is only informative for T.
- **Anomaly tail:** 0.044–0.098 % of T pings are >200 km offshore yet report rssi >−70 dBm
  (impossible for terrestrial reception at that range) — a small, genuine
  spoofing/inconsistency diagnostic. Also visible as the distance-band medians *rising* again
  at >100 km (−63/−64 dBm) instead of continuing to fall. Worth a per-ship anomaly count later.

### 6. Speed / course sanity — consistent, with useful sentinel confirmations
- `sog` ∈ [0, 15.9] kn (AS), [0, 13.4] (BB); **no negative values, none >30 kn**.
- `cog` ∈ [0, 360]; a small number of pings sit exactly at 360.0 (1,621 / 1,096 / 633) — a
  boundary artefact to normalise (360→0) before any circular arithmetic.
- **heading↔cog agreement is tight** where heading is valid and sog>1 kn: median |diff| 2.1°,
  p90 5.6°, only 2.88 / 3.23 / 3.35 % exceed 45° — so `heading=511` masking plus a moderate
  threshold cleanly separates "declared heading agrees" from "doesn't".
- **rot is mostly uninformative**: sentinel −128 in 14.5 % of pings, and of the valid-rot pairs
  **14.5–17.3 % report rot==0 while |Δcog|>5°** — i.e. rot and observed turn rate disagree
  often enough that rot alone is a weak signal (use observed Δcog, with rot as a secondary).
- `cog` vs `current_dir` is essentially orthogonal (median |diff| 87–92°, only ~16 % aligned
  within 30°) and `sog` vs `current_speed` correlation ≈ 0 (−0.01 to −0.03) — so
  current_direction/speed are *external forcing*, not aliases of the ship's motion. Useful as
  environment context, and confirms they don't leak the vessel's own kinematics.

---

## What B1 adds beyond A2

A2 covered sentinel rates, exact-duplicate rate, `ts` ranges, receiver mix and the AS→BB domain
shift. **B1 adds:**

1. **Placeholder completeness** — proves there is *no* textual placeholder anywhere
   (destination/receiver/ais_class/firmware/msg_type are all clean enumerations), not just that
   nulls are zero. A2 only checked nulls + sentinels.
2. **Receiver-dependent GPS jitter** — quantified sub-100 m positional noise, showing S is ~2×
   noisier than T. A2 did not measure positional noise at all. This bounds how tight any
   speed/straightness threshold can be, and flags that a jitter-based feature must be
   receiver-normalised.
3. **sog-vs-haversine physics check** — 0.33–0.76 % >5 kn disagreement and 0.11–0.17 %
   >30 kn implausible jumps; a new diagnostic for teleport/spoof candidates.
4. **dt structure per receiver *and* msg_type** — reveals `msg_type=3` as a slow channel and
   quantifies BB's 4.9 % vs AS's 0.66 % >1 h gap tail. A2 reported only a single median gap.
5. **rssi physics for T specifically** — the −0.80…−0.84 correlation with distance, the clean
   distance-band decay, and the 0.04–0.10 % offshore-high-rssi anomaly. A2 reported rssi means
   only.
6. **rot-vs-observed-turn disagreement** — 14.5–17.3 % of valid-rot pings say rot==0 while the
   ship visibly turned; a new caution for any rot-based feature.
7. **cog-vs-current / sog-vs-current orthogonality** — confirms current_* are external forcing.

## Reconciliation with A2 (explicit)

| metric | A2 | B1 | reconcile |
|---|---|---|---|
| nulls | none | none | agree |
| heading=511 | 5.00/4.97/4.99% | 5.00/4.97/4.99% | agree exactly |
| rot=−128 | 14.51/14.50/14.51% | 14.51/14.50/14.51% | agree exactly |
| nav_status=15 | 0.60/0.61/0.59% | 0.60/0.61/0.59% | agree exactly |
| duplicates | 0.99% | 0.990% excess / 1.980% involved | **same pairs, different denominator** |
| S receiver share | 62.8% train | 62.84% | agree |
| sog range | −0.00→15.90 (train) | 0.000→15.900 | agree (A2's −0.00 was float noise) |

No disagreements. The one deliberate divergence — duplicates 0.99 % vs 1.98 % — is fully
explained by multiplicity-2 groups and is documented in the script output.

## Caveats / limits

- Jitter is estimated from *reported* sog<0.5 kn, so a slowly drifting (truly moving) ship could
  contaminate the stationary sample; the median is robust to this but the p99 tail is not.
- Implied-speed checks assume great-circle displacement over the reported dt; a genuine
  repositioning/reporting gap can look like a jump. That is why the jump rate is flagged as a
  *diagnostic*, not a clean error rate.
- All numbers are diagnostic. **None of these aggregates may be used as production features**
  (same rule as the E10/W1 waiver).

## E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **not touched** | no side-table joins in B1; ping columns only |
| E2 nested cross-fitting | not exercised | no model |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | **extended** | new `work/scripts/b1_ping_quality.py`, run via `uv run`; INDEX/README bookkeeping |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | **quantified further** | rot/heading/nav_status verify + rot-vs-Δcog disagreement measured |
| E7 duplicate aggregation | **re-confirmed + reconciled** | 31k/18k/44k exact pairs; 0.99% vs 1.98% denominators |
| E8 uniform/balanced weights | not exercised | no model |
| E9 no sample_submission/LB signal | **honoured** | `sample_submission.csv` never opened |
| E10 audit log | **this table** | — |

**Label access:** `train_labels.csv` never opened; `sample_submission.csv` never opened.
**Waivers:** none needed for B1 (everything is label-free and read-only). Diagnostic aggregates
remain diagnostic-only per `work/audit/E10_waivers.md` W1.

## What is left

- B1 is complete and diagnostic-only. **A3 must not import these aggregates.**
- Suggested (optional) follow-ups for A3/A4, all label-free: (a) normalise `cog==360→0`;
  (b) make any jitter/straightness threshold receiver-aware (S ≈ 2× T noise);
  (c) compute the offshore-high-rssi anomaly as a **per-ship count** diagnostic (candidate
  `gps_spoofing` signal, to be validated in the nested protocol, not here);
  (d) keep `msg_type=3` in its own cadence bucket.
