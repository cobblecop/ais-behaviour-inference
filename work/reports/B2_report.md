# B2 — Label / registry-type puzzle

Task: `task_53fff64c21c1` / dispatch `ctx_0bb86b1dae3a`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` via `uv run` (python 3.12.13)
Status: **succeeded**.

> ## ⚠ DIAGNOSTIC ONLY
> **This is the one task permitted to read `train_labels.csv`, and it did so strictly for
> diagnostic EDA on TRAINING ships.** No label statistic was computed on unlabelled or test
> ships (they were never read). No label-derived value is a feature, prior, threshold,
> pseudo-label or model input. No model was trained. No test ship was hand-labelled.
> `sample_submission.csv`, leaderboard and the Kaggle token were not touched.
> **Every label-based table below is DIAGNOSTIC ONLY.**

Script: `work/scripts/b2_label_type_puzzle.py` → raw output `work/reports/b2_label_type_puzzle_output.txt`.
E1 status: `port_calls` and `registry_history` joins use the full E1 as-of rule (see §8). The
`licences` join here is a **mid-track diagnostic approximation** (track-midpoint in-window
check), **not** the full per-ping E1 rule — see §8 and the B3 requirement.

---

## Summary

| question | answer |
|---|---|
| Does physical size/draught/LOA track the **label** or the **registry type**? | **Primarily the registry type.** Within a given label, size/speed separate `vessel_type` strongly (\|Cohen d\| up to **2.69** on LOA, **1.47** on sog) while the shape/behaviour metrics do not (\|d\| < 0.15). Label and type are still **moderately associated** (MI 0.566 nats) — not independent — but the association is far from bijective. |
| Is the research↔fishing split inside `trawling`/`research_survey` licence-driven? | **Yes for the registry-type axis, no for the label axis.** Licence presence tracks `vessel_type` almost perfectly (fishing-registered 97.8–98.6 % licensed vs research-registered 0.3–2.2 %); it does **not** separate `trawling` from `research_survey` (both ≈98 % licensed when fishing-registered). |
| Is the cargo↔tanker split inside transit labels hull-size driven? | **Yes.** Draught/LOA/tonnage separate tanker- from cargo-registered ships by d ≈ +0.5–0.58, plus a large speed gap (d ≈ +1.35–1.47). |
| How much do label and registry type actually share? | Label~vessel_type **mutual information = 0.566 nats** over the four contested classes — a lot of information, but far from a bijection. |
| Which to trust? | **The label is the target (do not overwrite it); the registry type is a corrupted-but-useful *size* signal.** Neither may be used to infer test labels. |

## 1. Label × registry_type crosstab (DIAGNOSTIC ONLY)

Verified identical to the previously reported numbers:

```
vessel_type      bunker  cargo  fishing  reefer  research  tanker  tug
cargo_transit        30   1668       38      30        46    2598   31
tanker_transit       24   1932       32      30        31    1382   30
trawling             20     34     1496      29      1827      32   28
research_survey       4     19      710       8       323      16   10
```

- `cargo_transit` = 2,598 tanker + 1,668 cargo (as previously stated).
- `tanker_transit` = 1,932 cargo + 1,382 tanker.
- `trawling` = 1,827 research + 1,496 fishing.
- `research_survey` = 710 fishing + 323 research.
- **Mutual information(label ~ vessel_type) = 0.5660 nats** over 12,458 contested ships.

The split is near-symmetric: `cargo_transit` is majority *tanker*-registered and `tanker_transit`
is majority *cargo*-registered. That is the puzzle.

## 2. Physical evidence by (label, registry_type) (DIAGNOSTIC ONLY)

Key cells (means):

| label | registry | n | draught | LOA (ping) | gross tonnage | sog | straightness |
|---|---|---:|---:|---:|---:|---:|---:|
| cargo_transit | tanker | 2598 | 11.00 | 240.1 | 22,279 | 11.25 | 0.996 |
| cargo_transit | cargo | 1668 | 9.99 | 210.5 | 16,551 | 12.95 | 0.995 |
| tanker_transit | cargo | 1932 | 10.04 | 209.7 | 16,373 | 12.97 | 0.997 |
| tanker_transit | tanker | 1382 | 10.97 | 239.5 | 22,204 | 11.21 | 0.998 |
| trawling | research | 1827 | 5.24 | 65.0 | 920 | 4.59 | 0.999 |
| trawling | fishing | 1496 | 4.49 | 30.6 | 156 | 3.63 | 0.994 |
| research_survey | fishing | 710 | 4.46 | 30.6 | 158 | 3.45 | 0.996 |
| research_survey | research | 323 | 5.27 | 65.1 | 915 | 4.58 | 1.000 |

The size columns track `vessel_type` much more strongly than the label: a tanker-registered `cargo_transit` ship
looks like a tanker-registered `tanker_transit` ship (11.0 m draught, 240 m LOA), and a
cargo-registered one looks like a cargo ship regardless of whether its label is cargo or tanker.

## 3. Separation ratios (Cohen's d) — which field does the evidence track? (DIAGNOSTIC ONLY)

*Note: `sep_ratio` reports **|Cohen d|** (an absolute magnitude), so a "+" sign below denotes
magnitude, not the direction of the effect.*

| metric | cargo_transit (tanker vs cargo) | tanker_transit (cargo vs tanker) | trawling (research vs fishing) | research_survey (fishing vs research) |
|---|---:|---:|---:|---:|
| draught_mean | +0.550 | +0.509 | **+1.083** | **+1.148** |
| loa_ping_m | +0.575 | +0.570 | **+2.685** | **+2.649** |
| gross_tonnage | +0.539 | +0.542 | +1.162 | +1.841 |
| length_m | +0.575 | +0.570 | +2.684 | +2.649 |
| sog_mean | **+1.351** | **+1.470** | +1.261 | **+2.256** |
| slow_share | +0.039 | +0.008 | +0.069 | +0.085 |
| straightness | +0.035 | +0.026 | +0.131 | +0.115 |
| reversal_per100 | +0.049 | +0.013 | +0.061 | +0.082 |

**The size axis (draught/LOA/tonnage) and the speed axis have large between-registry-type
separation inside a single label, while the shape/behaviour axis (slow_share, straightness,
reversal rate) is almost orthogonal (d < 0.15).** So the registry type is essentially a
*size-and-speed* label, and the label is a *role/behaviour* label. They are not measuring the
same thing.

Note the LOA and registry `length_m` are numerically identical to ~0.25 m (see §6): the ping
`dim_bow`+`dim_stern` carries the registry length, so "ping LOA" is **not** an independent
physical measurement — it is a copy of the registry field. Any apparent "physics matches
registry" on LOA is therefore partly circular and must not be read as independent confirmation.

## 4. Hypothesis tests (DIAGNOSTIC ONLY)

### H1 — licence drives the research↔fishing split? **Partly: yes on registry type, no on label.**

```
trawling / registry=research : n=1827  licensed_asof=0.003  gears≈{}          (0.3%)
trawling / registry=fishing  : n=1496  licensed_asof=0.978  gears≈trawling    (97.8%)
research_survey / registry=research : n=323  licensed_asof=0.022           (2.2%)
research_survey / registry=fishing  : n=710  licensed_asof=0.986           (98.6%)
```

- **Licence presence is essentially the `vessel_type` axis**: fishing-registered ships are
  ~98 % licensed, research-registered ~0–2 %. So `licences.csv` is a near-perfect proxy for
  "registry type = fishing".
- But it does **not** split the two labels: within `registry_type = fishing`, licence rate is
  **97.8 % (trawling)** vs **98.6 % (research_survey)** — indistinguishable. So the
  `trawling` vs `research_survey` distinction is **not** licence-driven.
- **Verdict:** the research-vs-fishing *registry* split is driven by licence + size; the
  *label* split (trawling vs research_survey) must be driven by operating behaviour, which the
  shape metrics only weakly capture here (slow_share/straightness d < 0.1) — consistent with
  these two labels being the hardest to separate.

### H2 — cargo↔tanker split is hull-size driven? **Yes.**

Within both transit labels, draught rises ~1 m and LOA ~30 m for tanker-registered ships
regardless of label (d ≈ 0.5–0.58 on size; d ≈ 1.35–1.47 on speed). **Verdict: supported.**
The "cargo vs tanker" confusion inside the transit labels is a *hull-size/draught/speed*
artifact of the registry field, not a behavioural ambiguity in the label.

## 5. Bimodality within each label (DIAGNOSTIC ONLY)

| label | metric | n | mean | std | min | max | skew |
|---|---|---:|---:|---:|---:|---:|---:|
| cargo_transit | draught_mean | 4441 | 10.58 | 2.04 | 3.10 | 15.00 | 0.28 |
| cargo_transit | loa_ping_m | 4441 | 227.92 | 54.79 | 16.0 | 330.0 | −0.14 |
| tanker_transit | loa_ping_m | 3461 | 221.08 | 56.06 | 17.0 | 330.0 | −0.17 |
| trawling | loa_ping_m | 3466 | 50.49 | 25.07 | 15.0 | 314.0 | **2.45** |
| trawling | sog_mean | 3466 | 4.18 | 0.98 | 0.10 | 14.49 | 2.55 |
| research_survey | loa_ping_m | 1090 | 44.46 | 31.49 | 15.0 | 321.0 | **4.12** |
| research_survey | sog_mean | 1090 | 3.86 | 1.12 | 0.10 | 14.12 | 4.31 |

The **strong positive skew in `trawling`/`research_survey` LOA (2.45 / 4.12)** is the
signature of a mixture: a large 30 m fishing mode plus a smaller 65 m research mode inside each
label. That is direct evidence that these two labels are *mixes of the same two physical vessel
populations*, i.e. the label is not cleanly aligned with physical role.

Transit labels are unimodal on LOA (skew ≈ −0.15) but still bimodal on draught by registry type.

## 6. Misdeclaration candidates (DIAGNOSTIC ONLY)

`|ping_LOA − registry_length|` is **0.25–0.29 m across ALL (label, type) cells** — i.e. the ping
dimensions are **near-copies (<=0.30 m)** of the registry length. **Consequence: there is no independent
size signal to detect misdeclaration; the agreement is circular.** Misdeclaration can therefore
*not* be inferred from LOA agreement — any such feature would be tautological.

## 7. Conclusion & recommended downstream treatment

1. **The label is the prediction target and must not be rewritten from registry data.** The two
   fields mostly measure different things: the label is a *role/behaviour* class, the registry
   type is a *size/speed* descriptor. They are **moderately associated (MI 0.566 nats)** rather
   than independent, but the association is not bijective and the confusions are near-symmetric,
   so registry type cannot reconstruct the label.
2. **Registry `vessel_type` is a valid but weak/partial feature** for size-class and speed
   priors (d up to ~2.7 on LOA, ~1.5 on speed). It is "corrupted by design" as the plan states.
   Keep it as a **categorical** feature plus derived size/speed interactions; do **not** treat
   it as ground truth.
3. **`dim_bow`/`dim_stern` and registry `length_m` are near-copies (<=0.30 m apart).** Do not
   compute a "declared vs observed size mismatch" feature — it is tautological. Keep one size
   column, not three.
4. **`licences.csv` is effectively a manufacturing source of `vessel_type=fishing`**, not a
   licence-status signal. Licence-present is ~98 % for fishing-registered and ~0–2 % for
   research-registered. Use *licence × gear* jointly with behaviour, never licence alone, or you
   are just re-encoding the registry type.
5. **For test ships:** never infer or hand-label from registry type, licence presence, or any
   of these diagnostic tables. Model them as features only, under E2 nested cross-fitting, and
   let the model learn the (weak) association. The label distribution of the 18 classes must
   come from training only.
6. **B3 requirement (E1):** B2's licence result is a **mid-track diagnostic approximation**
   only. B3 must re-derive licence features with the **full per-ping E1 rule** —
   `valid_from <= ping_date <= valid_to` **plus sector AND gear matching at each ping** — before
   any licence/gear feature is used in modelling.
7. **The hardest pairs** are `trawling` vs `research_survey` (identical licence rate; shape
   metrics d < 0.1) and `cargo_transit` vs `tanker_transit` (same size/speed materials). Expect
   low per-class F1 on these; per-class thresholds (E8) and the binary-detector approach in the
   plan are the right tools.

## 8. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| **E1 as-of** | **PARTIAL / approximated** | **`port_calls`**: full E1 (`departure < track_start`). **`registry_history`**: full E1 strict UTC (`date < date(track_start)`). **`licences`**: only a **mid-track diagnostic approximation** (`valid_from <= track-midpoint date <= valid_to`) — **NOT** the per-ping `valid_from <= ping_date <= valid_to` rule and **no** sector/gear matching. **No `sectors.csv` join is performed.** **B3 MUST implement the full per-ping E1 licence rule with sector AND gear matching.** |
| E2 nested cross-fitting | not exercised | no model |
| E3 pair-label discipline | n/a | no encounter pairs built |
| E4 reproducibility | **extended** | new script + output committed; run via `uv run` |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | respected | kinematics use `cog`/`sog` only; `rot=-128` sentinel never used as a numeric |
| E7 duplicate aggregation | respected | per-ship stats are aggregates; duplicates do not create extra ships |
| E8 uniform/balanced weights | not exercised | no model |
| E9 no sample_submission/LB signal | honoured | not opened |
| **E10 audit log** | **this table + §"DIAGNOSTIC ONLY"** | label use is explicit and scoped |

**Label access:** `train_labels.csv` was read **only** here, only for training ships, only
diagnostically. `sample_submission.csv` never opened.

**Waiver (recorded):** the intentional read of `train_labels.csv` for diagnostic EDA is the
B2 scope explicitly authorised by the dispatch. It is **not** used to produce any feature, prior,
threshold, pseudo-label, model input or test label. Recorded in `work/audit/E10_waivers.md` W3.

## 9. What is left

- B2 complete. All label-derived numbers are diagnostic and must not be imported by A3/A4/A5.
- Also applied the three folded-in bookkeeping fixes: `work/INDEX.md` gained the B1-FIX spec/
  review/report (+ B2) rows and the B2 script/output; `work/reports/B1_FIX_report.md` now uses a
  durable `diff -q <(uv run ...)` check instead of `/tmp` files; `work/reports/B1_report.md`
  splits `msg_type=3` median dt into unlabelled 1759 s and test 1765 s.
