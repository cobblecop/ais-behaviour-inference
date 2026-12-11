# PAIRWISE — identity_swap stitch, rescue_assist tow, and the 4-class edge classifier

**Task** `task_e4e7fc224167` · **Dispatch** `ctx_bf5a75f85a03` · **Spec** `work/specs/PAIRWISE_spec.md`
**Seed** `20261210` · **Labels** TRAIN-only targets/evaluation (**W-PAIR-1**) · **Partner labels** never features.

Status: **succeeded** (with one honest negative result: the identity_swap detector is not trainable).

---

## 1. Headline

| detector | definition | positive edges | OOF AP | OOF P/R @ p≥0.3 | ship-level P/R @ p≥0.5 (train) | verdict |
|---|---|---:|---:|---|---|---|
| **fuel_transfer** (D) | both endpoints labelled | **59** / 1,046 | **0.8588** | 0.781 / 0.847 | **0.885 / 0.632** (122 flagged) | **strong — ship as Section 5 feature** |
| **catch_transshipment** (D) | both endpoints labelled | **50** / 1,046 | **0.7493** | 0.764 / 0.840 | **0.875 / 0.529** (104 flagged) | **strong — ship as Section 5 feature** |
| **rescue_assist** (C, D) | both endpoints labelled | **5** / 1,046 | 0.7295* | 0.667 / 0.400 | 0.833 / 0.227 (6 flagged) | *suggestive but 5 positives — weak signal only* |
| **identity_swap** (B, D) | both endpoints labelled | **0** / 1,046 | — | — | — | **NOT TRAINABLE — do not ship** |

\* AP on 5 positives is statistically fragile; per-fold AP is 1.0 only because four folds hold ≤ 2 positives.

Everything below is measured, not assumed; the label-noise caveat from C3 applies to every number
(OOF AP is measured against noisy TRAIN labels).

---

## 2. A — the label-free edge dataset

**Edge unit:** one row per unordered pair with ≥ 1 episode at the 1 km FE2 primary threshold
(**4,560 pairs**, canonical `a_ship < b_ship`), features aggregated over that pair's episodes at
every threshold plus label-free ±6 h ping windows around each 1 km episode.

| quantity | value |
|---|---|
| edge rows | **4,560** · 230 columns (226 features + pair/a/b/domain) |
| pair split composition | train↔train 1,046 · unlabelled↔unlabelled 1,428 · test↔unlabelled 788 + 772 · test↔test 526 |
| train↔BB edges | **0** (measured again here; the seas are disjoint — training can never see a BB label) |
| ships touched | 8,201 of 65,000 (1,957 train / 6,244 BB) |
| supervised training edges | 1,046, every pair's endpoints in the SAME C1 fold (asserted, 1,046/1,046) |

**Feature families (226 raw):**

1. **1 km episode aggregation** (26): episode count/time/span, min/median distance, relative
   SOG, COG alignment/same/opposite, shared-slow, night, distance-to-shore, depth, nav-status-2
   envelope, draught delta/difference, LOA-close.
2. **Other thresholds** (9): episode counts/time at 5 km, 0.5 km, 0.2 km and the tighter minimum
   distances (0 = genuinely no episode there; minimum distance NaN when undefined — no imputation).
3. **±6 h ping windows** (162): per ship pre/post mean/min SOG, SOG≤1 fraction, nav_status==2
   fraction, distance-to-shore, window displacement (first vs last ping), toward-port bearing
   fraction (COG within ±45° of the bearing to the ship's nearest port, ≤ 400 km), circular COG
   resultant; collapsed to symmetric per-episode envelopes (lo/hi across the two ships) plus
   post-window COG alignment between the two ships, per-ship shore-distance drop, and a
   drift-pair flag (one ship SOG ≤ 1 kn while the other ≥ 3 kn).
4. **Identity-swap stitch diagnostics** (7): FE2's ±6 h identity pass reused verbatim —
   `stitch_gain` (LOA convergence), signature changes, reciprocal change, stitch flag.
5. **Static registries** (22): vessel-type one-hots for both roles, tanker–bunker / fishing–reefer
   / fishing–tanker / tug–cargo / tug–tanker compatibility, tug involvement, research pair,
   static length difference (E1-safe: time-invariant `vessels.csv` only).

**Gate (mirrors FE2's rule at edge scale):** KS ≥ 0.20 → DROP (region proxy), 0.10 ≤ KS < 0.20 →
RELATIVISE (fold quantile-rank), else KEEP; edge-scale degeneracy (< 20 valid / ≤ 5 non-zero /
≤ 2-value flag with ≤ 10 non-zero — all counted on **!= 0**) → DROP. Result:
**KEEP 125 · RELATIVISE 62 · DROP 39**. Post-transform KS collapses for most REL columns
(e.g. `rel_sog_mean` 0.114 → 0.034, `depth_m` 0.131 → 0.005); four stay ≥ 0.10 after ranking
(`dur_max_h` 0.107, unchanged — the two seas' reference quantiles are near-identical for it;
`sog_min_post_lo_min` 0.129, `sog_le1_frac_post_hi_mean` 0.127, `drift_pair_frac` 0.176 — the
last slightly WORSE than its raw 0.134, a known limit of rank transforms on near-degenerate
flags). All four are kept RELATIVISE (never raw) and flagged here rather than silently
re-decided. The top-KS drops are exactly the
expected region proxies: window ping counts (`n_pre_hi`, `n_post_hi`, …) and 5 km episode counts —
"how much slow traffic is around" is a sea property, not a behaviour property.

---

## 3. B — identity_swap stitch detector: NOT TRAINABLE (honest negative)

The spec's positive definition is *both endpoints labelled identity_swap*. Measured supply:

| threshold | train↔train pairs | both-IS | one-IS |
|---|---:|---:|---:|
| 5 km | 11,063 | **0** | 37 |
| 1 km (primary) | 1,046 | **0** | 7 |
| 0.5 km | 397 | **0** | 2 |
| 0.2 km | 183 | **0** | 0 |

Only **6 of 78** identity_swap ships have any 1 km episode at all (22 of 97 rescue_assist ships do).
The FE2 mechanism itself found the reason: over all 7,212 primary episodes the identity pass scores
**stitch > 0 on 0 episodes** and **reciprocal signature change on 0 episodes** (median |stitch_gain|
= 0.000 m; the maximum |gain| anywhere is 47.25 m — LOA measurement noise, and still flagged by
nothing because the signature-change side is always false). `dim_bow`/`dim_stern` change for 8 of
25,000 train ships and `firmware`/`ais_class` for 0 — mid-track transponder swaps are structurally
absent from this dataset, exactly as FE2 §5 concluded.

**Verdict:** a supervised stitch detector has no positive example to learn from. No model was
trained, no IS score column is emitted (all NaN in `pairwise_ship_scores.parquet`), and Section 5
should NOT expect identity_swap help from pairwise evidence. If the class is to be separated at
all, it needs a different signal family (behavioural sequence models — the Group 8 direction), or
an explicit rule based on registry/track discontinuities that this dataset does not contain.

---

## 4. C — rescue_assist tow detector: suggestive, tiny support

Binary LightGBM on the 1,046 train↔train edges (class-balanced weights, E8), OOF over the five C1
folds, features = 125 KEEP + 62 RELATIVISE (fold quantile-rank; E2 — a validation edge's own fold
never contributes to its reference):

| metric | value |
|---|---|
| positive edges | **5** (strict) / 18 (one-endpoint, sensitivity only) |
| OOF AP (strict) | 0.7295 · per-fold AP 1.0, 1.0, n/a (0 pos), 1.0, 1.0 |
| top-5 precision / recall | 0.60 / 1.00 |
| p ≥ 0.3 precision / recall (n_pred = 3) | 0.667 / 0.400 |
| ship-level @ p ≥ 0.5 | 6 train ships flagged, 5 carry the label (P = 0.833); recall 5/22 = 0.227 of RA ships with edges |

The tow-flavoured features behave as designed (pre-window drift envelope, partner asymmetry,
post-window COG alignment/toward-port), and the few positives rank high. But **5 positives cannot
support a detector**: per-fold AP is 1.0 by construction (≤ 2 positives per fold), and the full-fit
model flags 40 BB ships ≥ 0.5 — over-coverage that OOF does not support. **Use at most as a weak
post-processing signal; do not treat the RA edge score as evidence on its own.**

---

## 5. D — the 4-class edge classifier (one-vs-rest)

Same protocol as C, one binary model per class; identity_swap skipped (0 positives):

| class | OOF AP | per-fold AP range | top-k precision (k = n_pos) | p ≥ 0.3 P / R | p ≥ 0.1 P / R |
|---|---:|---|---:|---|---|
| fuel_transfer | **0.8588** | 0.661 – 0.983 | 0.814 (k=59) | 0.781 / 0.847 | 0.788 / 0.881 |
| catch_transshipment | **0.7493** | 0.615 – 0.897 | 0.780 (k=50) | 0.764 / 0.840 | 0.763 / 0.900 |
| rescue_assist | 0.7295* | 1.0, 1.0, n/a, 1.0, 1.0 | 0.600 (k=5) | 0.667 / 0.400 | 0.600 / 0.600 |
| identity_swap | — | — | — | — | — |

Sensitivity (one-endpoint definition, **not shipped** as a score column): FT 0.742 · CT 0.624 ·
RA 0.533 — lower AP, as expected for the noisier definition; reported so the strict result can be
judged against it.

**Ship-level view (train, OOF scores; the number Section 5 would actually consume):**

| class | labelled ships | with ≥ 1 edge | flagged @ p ≥ 0.5 | ship precision | ship recall (of ships with edges) |
|---|---:|---:|---:|---:|---:|
| fuel_transfer | 634 | 171 | 122 | **0.885** | **0.632** (108 ships) |
| catch_transshipment | 595 | 172 | 104 | **0.875** | **0.529** (91 ships) |
| rescue_assist | 97 | 22 | 6 | 0.833 | 0.227 (5 ships) |
| identity_swap | 78 | 6 | 0 | — | 0.000 |

BB-side scores (full fit — no BB label exists, and no BB ship was ever in training):
FT ≥ 0.5 on 124 ships, CT ≥ 0.5 on 210, RA ≥ 0.5 on 40 (the RA over-coverage noted above).

**Reciprocity (from predicted probabilities only):** every edge carries ONE probability, expanded
identically to both roles (`len(role-expanded) == 2 × edges`, asserted); per-ship scores are
max/sum over the same undirected edge set for both endpoints; no label enters anywhere in the
expansion. Ship A and ship B therefore always agree on the score of their shared edge — by
construction, and verified by the role-expansion assertions in the log.

---

## 6. E — honest evaluation and the Section 5 decision

1. **fuel_transfer / catch_transshipment edge scores are strong enough to ship as Section 5
   features.** OOF AP 0.86 / 0.75 is stable across all five folds (min 0.66 / 0.61), the flagged
   ships are 88 % / 88 % precision at p ≥ 0.5, and the signal is complementary to the per-ship
   Group 6 block (G6-ABLATION showed the static KEEP/REL per-ship encounter features add little;
   the edge-level ±6 h dynamics add a different, stronger view). Recommended consumption: add
   `{cls}_max` and `{cls}_sum` (train = OOF, BB = full fit, `score_source` column marks which) as
   features for those two classes; NaN (no edge) must stay NaN — "no encounter" is not "score 0".
2. **rescue_assist: post-processing signal at most.** Five positives cannot train a reliable
   model; the OOF top-5 behaviour is encouraging but the full-fit BB coverage (40 flagged) is not
   supported by OOF. If used at all, use it only to break ties near the decision boundary, never
   as a standalone feature.
3. **identity_swap: nothing to ship.** Zero positive edges at every threshold; the stitch family
   is structurally empty in this dataset.
4. **Label-noise caveat:** all metrics are measured against noisy TRAIN labels (C3); APs are
   lower bounds on the true ranking quality to the extent labels are wrong.
5. **How to combine:** the edge scores enter as extra columns of the Section 5 feature matrix (or
   as a per-class prior multiplier on the 18-class model's probabilities for FT/CT); the
   per-class threshold/multiplier tuning remains the main Section 5 lever and is unchanged by
   this task.

---

## 7. F — documentation corrections folded in

1. **G6_ABLATION_report §10.1 episode count.** The split composition line said
   "test↔unlabelled 17,407", which covered only the pairs whose canonical `a_ship` is the test
   ship. Corrected to **34,733** (= 17,407 with `a_ship` test + 17,326 with `a_ship` unlabelled);
   the four components now sum to the 102,278 episode total (21,818 + 34,733 + 12,668 + 33,059).
   A dated correction note is in the report; `train↔BB = 0` was re-measured here and stands.
2. **FE2 degeneracy `!= 0` vs code `> 0`.** `fe2_encounter.py` counted non-zero ships with
   `> 0` while FE2-FIX §2.1 (and G6 §10.2) document the gate on `!= 0`. The code now counts
   `!= 0`. To keep code and artefacts consistent, the full FE2 pipeline was re-run after the
   edit (E10-W4 style disclosed reproducibility check): all six artefacts
   (`fe2_encounter.parquet`, `fe2_manifest.csv`, `fe2_episodes.parquet`, `fe2_symmetry.csv`,
   `fe2_shift.csv`, `fe2_output.txt`) are **byte-identical** to the committed copies (md5-verified
   before/after), the degenerate set is unchanged, and the decisions stand at
   **KEEP 33 · RELATIVISE 7 · DROP 21**.

---

## 8. Determinism

Two consecutive full runs of `pairwise_detectors.py` produce **byte-identical** artifacts
(md5-verified across runs): the edge dataset, the manifest, the per-ship scores, and every metrics
CSV including the deterministic log. Mechanism: DuckDB `threads = 1`, one deterministic
representative per `(ship_id, ts)` and per `(ship_id, bucket)` (E7), `mergesort` ordering
everywhere, LightGBM `deterministic=True, force_row_wise=True, num_threads=4, random_state=20261210`
(same recipe as the baseline). Wall-clock seconds are printed to the console only and excluded
from the log (same convention as FE1/FE2).

---

## 9. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of | **respected** | the only side-table reads are time-invariant statics (`vessels.csv` type/length, `ports.csv` positions); window features read the ship's OWN track pings, never a post-hoc side-table value; no port_calls/licence/registry join is added |
| **E2** nested cross-fitting | **respected** | C1 primary outer folds consumed verbatim; the RELATIVISE quantile-rank is fitted per fold on training edges (fold k's reference excludes fold k) + the label-free BB pool; the KS/PSI gate is label-free (AS vs BB split, not labels); no label-derived artifact enters a feature |
| **E3** pair-label discipline | **respected** | partner pings/registry only — partner labels are never features (labels exist only as edge TARGETS); encounter pairs stay in one fold (asserted 1,046/1,046; C1 components cap at 100); reciprocity from predicted probabilities only |
| **E4** reproducibility | **honoured** | two-run byte-identical, deterministic log, script + uv.lock committed |
| **E5** Kaggle privacy | **n/a / honoured** | no token, no upload, no external data in this task |
| **E6** sentinel masking | **applied** | window stats never use heading/rot; `nav_status` only compared to 2 (15 = sentinel, never a value); episode kinematics inherited from FE2 which masks the same sentinels |
| **E7** duplicates | **applied** | exact `(ship_id, ts)` collapse before every window aggregation (`row_number()` dedup CTE); episode counts come from FE2's deduped pair-buckets |
| **E8** weights/thresholds | **applied** | class-balanced sample weights from the training edges only; no empirical-prior weighting, no label smoothing; the detectors ARE the rare-class binary models the gate asks for |
| **E9** sample_submission/LB | **honoured** | never read; no submission written or changed by this task |
| **E10** audit | **this table** | the FE2 re-run after the `!= 0` fix is a disclosed reproducibility check (artifacts byte-identical, decisions unchanged); no new label analysis beyond the TRAIN-only targets/evaluation defined by the spec |

**W-PAIR-1 (standing waiver):** `train_labels.csv` is read only as the edge TARGET and the
evaluation reference for TRAIN ships. It is never a feature, never a prior, never a threshold.
The edge dataset and the per-ship score tables contain no label and no fold column (fold
assignment is label-stratified and therefore stays internal; edge-level OOF probabilities live in
`work/reports/pairwise_oof_edges.parquet`, gitignored and regenerable, alongside the TRAIN y).

---

## 10. Artifacts and tracking

| path | content | tracking |
|---|---|---|
| `work/scripts/pairwise_detectors.py` | the pipeline | **tracked** |
| `work/features/pairwise_edges.parquet` | 4,560 × 230 edge dataset — **no label/fold column** | **tracked** (~8 MB) |
| `work/features/pairwise_edge_manifest.csv` | KS/PSI/nan/degeneracy gate, 226 rows | **tracked** |
| `work/features/pairwise_ship_scores.parquet` | 65,000 × 12 per-ship scores — **no label/fold column**; `score_source` marks oof vs full_fit_bb | **tracked** |
| `work/reports/pairwise_oof_edges.parquet` | edge-level OOF probs + TRAIN y (regenerable) | gitignored |
| `work/reports/pairwise_metrics.csv` / `pairwise_per_class.csv` / `pairwise_fold_metrics.csv` / `pairwise_coverage.csv` / `pairwise_score_summary.csv` / `pairwise_stitch_diagnostics.csv` | OOF metrics, ship-level view, per-fold AP, coverage, score distributions, stitch diagnostics | **tracked** (TRAIN-label waiver, same discipline as the baseline CSVs) |
| `work/reports/pairwise_output.txt` | deterministic log | **tracked** |

Data files untouched (read-only); raw-data md5s unchanged from the A1 baseline.

---

## 11. What is next

1. Fold `fuel_transfer_max/sum` and `catch_transshipment_max/sum` into the Section 5 matrix and
   re-run the threshold/multiplier search with and without them (the G6-ABLATION harness is the
   template; the edge scores are the only new columns).
2. If RA matters for the final submission, consider a targeted rule (drift + tug partner +
   shoreward post-drift) instead of a learned detector — five positives will never train one.
3. identity_swap stays a write-up honesty point: the class exists in the labels but has no
   observable transponder mechanism in this dataset.
