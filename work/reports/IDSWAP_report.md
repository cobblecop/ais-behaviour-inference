# IDSWAP — identity_swap track-discontinuity + global stitch detector

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210` everywhere
**Env:** repo-local `.venv` via `uv run`
**Status:** **evaluated, no CI-supported signal — no candidate submission written.**
The new track-discontinuity + global-stitch detector reaches OOF AP **0.0683** vs the ensemble's
own identity_swap probability baseline **0.0725** (Δ −0.0041, paired-bootstrap CI
[−0.0490, +0.0359], p(Δ>0)=0.442), and its top-k ranking is no better either. Per the adoption
rule (`delta > 0` and `lo > 0`), **`outputs/submission_idswap.csv` was not written** and
`outputs/submission.csv` is untouched. Honest negative: identity_swap does not separate here.
No labels were used as features; no test/unlabelled labels; no data modified.

---

## Data and candidate counts

| split | pings | ships | consecutive edges | jump events (>40 km/h or >50 km, top-5/ship) |
|---|---:|---:|---:|---:|
| train | 4,538,039 | 25,000 | 4,468,108 | 4,819 |
| test | 1,898,423 | 15,000 | 1,864,627 | 4,058 |
| unlabelled | 3,171,783 | 25,000 | 3,115,379 | 6,939 |
| **all** | 9,608,245 | 65,000 | 9,448,114 | **15,816** |

Global stitch matching (3-D KDTree on `(x, y, t)`, no proximity cap): **6,810** events found a
cross-ship partner; **1,568** were reciprocal-consistent (before/after pair within 100 km both
ways). Per-ship feature table: 65,000 × 47 (44 features + ids), label-free.

## Method

1. **Per-ship discontinuity scan** (sentinel-cleaned: heading 511 → NaN; duplicate/short-`dt`
   edges dropped): implied speed (`distance/dt`), jump distance, COG/heading breaks (with
   `sog>2`), draught changes, dimension changes (`dim_bow+dim_stern`), `ais_class`/`firmware`
   changes, time gaps; aggregated to max/mean/counts per ship.
2. **Global stitch matching (not proximity-limited).** Each jump event is
   `(ship, t_before, pos_before, t_after, pos_after, self_error=|pos_before−pos_after|)`. All
   event *after* endpoints form a KDTree in `(lon·cos φ·111 km, lat·111 km, t·10 km/h)`; for each
   event's before-position at its after-time we look for another ship's after-endpoint within
   200 scaled units and require |Δt| ≤ 2 h (after) / 3 h (before). The partner is scored by the
   symmetric continuation error `0.5·(dist(A_before,B_after)+dist(B_before,A_after))`;
   `stitch_gain = self_error − reciprocal_error`. Per-ship aggregates: number of events, max/mean
   stitch gain, count of positive gains, min reciprocal error, count of reciprocal-consistent
   partners.
3. **Context:** 16 FE1 columns (track hours, draught/dimension/ais_class/firmware/flag/name
   changes, heading-COG slip, gaps, loiter/straightness, vessel type, flag) — all label-free.
4. **Detector:** LightGBM binary (300 trees, lr 0.03, 7 leaves, `deterministic=True`, fixed
   iterations, no outer early stopping), class-balanced weights (78 positives up-weighted),
   C1 primary folds, 5-fold OOF.

## Results (OOF, TRAIN only)

| model | OOF AP |
|---|---:|
| track-discontinuity + stitch detector | 0.0683 |
| ensemble `p_identity_swap` baseline | **0.0725** |
| Δ | −0.0041 |

**Paired bootstrap (1,000, seed 20261210):** Δ −0.0041, CI **[−0.0490, +0.0359]**, p(Δ>0)=0.442
→ no improvement.

**Per-fold AP (detector / baseline):**

| fold | positives | detector | baseline |
|---:|---:|---:|---:|
| 0 | 16 | 0.0110 | 0.1117 |
| 1 | 16 | 0.1972 | 0.1862 |
| 2 | 15 | 0.0262 | 0.0752 |
| 3 | 15 | 0.0150 | 0.0092 |
| 4 | 16 | 0.0754 | 0.0171 |

The detector wins 2 of 5 folds but is unstable across folds — the signature of 15–16 positives
per fold.

**Top-k (TRAIN OOF, 78 positives):**

| k | detector hits | baseline hits | detector precision |
|---:|---:|---:|---:|
| 25 | 5 | **6** | 0.200 |
| 50 | 5 | **7** | 0.100 |
| 100 | 5 | **7** | 0.050 |
| 250 | 8 | 7 | 0.032 |
| 500 | 11 | **12** | 0.022 |

**Thresholds:** at 0.7 the detector flags 237 ships for 8 hits (precision 0.034, recall 0.103);
at 0.1 it flags 10,868 for 58 hits (precision 0.005, recall 0.744). No operating point is useful.

## Failure modes (why this is an honest negative)

- **Few real discontinuity partners.** Only 1,568 reciprocal-consistent stitch events exist
  across 65k ships. A genuine swap should leave both halves of the ID near a common time/place,
  but the data rarely shows a clean reciprocal pair — either the swap is not a track-geometry
  event in this build, or the ping cadence/gaps hide it.
- **Sentinel/duplicate noise dominates the jump statistics.** The 78 positives do not
  concentrate at large implied-speed or large-jump ships more than the ensemble's own probability
  already does.
- **78 positives / 25,000 rows** (0.31 %). With 44 features the detector cannot learn a stable
  ranking; AP is dominated by fold noise.
- **Consistent with prior findings:** PAIRWISE edge detectors (AP 0.86 FT / 0.75 CT, identity_swap
  OVR AP 0.023) and FE2 (only 8/25k ships change dims, 0 change firmware/ais_class) already
  suggested identity_swap is not a proximity or static-metadata story. This task tested the
  remaining track-discontinuity hypothesis and it also fails.

## Artifacts and determinism

- Per-ship feature table: `work/reports/idswap_ship_features.parquet` (65,000×47, label-free,
  gitignored).
- Per-ship scores for all 65k: `work/reports/idswap_ship_scores.parquet`
  (`ship_id, split, score_source ∈ {oof, full_fit}, idswap_score` — **no label/y/fold column**;
  train = OOF, test/unlabelled = full-train detector; gitignored).
- Two full runs of the final script are **byte-identical** for all six artifacts
  (`idswap_metrics.csv`, `idswap_per_fold.csv`, `idswap_topk.csv`, `idswap_bootstrap.csv`, and
  both parquets), verified with `md5sum -c`. Detector and stitch stages are seed-pinned /
  deterministic; no RNG except the fixed-seed bootstrap.

## E1–E10 audit (IDSWAP scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | features use only the ship's own ping sequence and other ships' positions at the same/near time; no post-track side-table values |
| E2 nested cross-fitting | **PASS** | detector OOF on C1 folds, fixed iterations, no outer early stopping; full-train fit only scores test/unlabelled |
| E3 pair-label discipline | **PASS** | partner labels NEVER used; stitch matching uses positions/times only |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run byte-identical; stray `-l` removed |
| E5 Kaggle privacy | **N/A — waived (W-IDSWAP-1)** | no upload, no token, no external data |
| E6 mask sentinels | **PASS** | heading 511 masked before any heading break; duplicate/short-dt edges dropped |
| E7 duplicate aggregates | **PASS** | zero/short-`dt` duplicate edges excluded from speed/jump statistics |
| E8 balanced weights | **PASS** | class-balanced binary weights, rare positives protected by up-weighting; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | sample_submission never read (no candidate written); no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-IDSWAP-1 |

**Waiver W-IDSWAP-1 (E5/E10):** no Kaggle dataset/notebook, token, or external AIS data touched;
only the provided pings + committed artifacts + `train_labels.csv` (target/eval) were read. No
hand-labelling. The candidate submission was correctly withheld.

## Deliverables

| path | content |
|---|---|
| `work/scripts/identity_swap_detector.py` | discontinuity scan + global stitch + detector + guarded candidate writer |
| `work/reports/IDSWAP_report.md` | this report |
| `work/reports/idswap_metrics.csv` | detector vs ensemble OOF AP + signal flag |
| `work/reports/idswap_per_fold.csv` | per-fold AP detector vs baseline |
| `work/reports/idswap_topk.csv` | top-k and threshold precision/recall |
| `work/reports/idswap_bootstrap.csv` | paired AP bootstrap (1,000, seed 20261210) |
| `work/reports/idswap_output.txt` | run transcript |
| `work/reports/idswap_ship_features.parquet` | 65,000×47 label-free features (gitignored) |
| `work/reports/idswap_ship_scores.parquet` | 65,000 label-free scores (gitignored) |