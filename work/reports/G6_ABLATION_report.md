# G6-ABLATION — what the Group 6 encounter block is worth to LGBM-A

**Task** `task_f1b3057d8931` · **Dispatch** `ctx_f769d06ae579` · **Spec** `work/specs/G6_ABLATION_spec.md`
**Seed** `20261210` everywhere · **Folds** C1 primary (`work/reports/c1_folds_primary.csv`), consumed verbatim.
**Script** `work/scripts/g6_ablation.py` · **Raw log** `work/reports/g6_ablation_output.txt`

Status: **succeeded**. Recommendation: **keep FE1-only for the main model**; the Group 6 block does
not clear the decision rule (see §7).

---

## 1. Headline

| variant | feature matrix | OOF macro-F1 | Δ vs A | OOF top-1 acc | Δ vs A |
|---|---|---|---|---|---|
| **A** reference | FE1 53 KEEP + 55 REL = **108** | **0.3294** | — | 0.4659 | — |
| **B** + G6 KEEP | + 33 FE2 KEEP raw = **141** | **0.3312** | **+0.0018** | 0.4645 | −0.0014 |
| **C** + G6 REL | + 33 KEEP + 7 G6 REL = **148** | **0.3309** | **+0.0015** | 0.4654 | −0.0005 |

* Reference A reproduces the committed LGBM-A **exactly**: 0.3294 macro-F1 and 0.4659 accuracy,
  same folds, same hyperparameters, same class-balanced weights, argmax. The 3-member ensemble
  (0.3379) was **not** touched.
* B and C each add less than +0.002 macro-F1; the ship-level paired bootstrap interval for both
  deltas **crosses 0** (§6). Neither meets the "positive delta with a CI that excludes 0" half of
  the decision rule.
* The rare-class half of the rule is also not met: C improves `rescue_assist` (+0.064 F1) and
  `unlicensed_fishing` (+0.028) but **degrades** `catch_transshipment` (−0.032), `mpa_fishing`
  (−0.015), `going_dark` (−0.010) and `rendezvous_wait` (−0.003 F1 / −0.005 recall). "Materially
  improves targeted rare classes **without degrading the rest**" is therefore false.
* Consequence: the model keeps FE1 only, and Section 5 effort goes to per-class thresholds and
  rare-class detectors rather than to shipping the encounter block.

## 2. Feature contract (identical folds, seed, model and weights across A/B/C)

* **A** is the exact `baseline_model.py` LGBM-A path: `fe1_base.parquet[53 KEEP]` plus 55
  RELATIVISE columns rebuilt inside every outer fold by `fe1_featurize.fold_relativise()` (AS
  reference = that fold's 20,000 training ships only; BB reference = the label-free
  unlabelled+test pool). Hyperparameters `num_leaves=15, lr=0.10, colsample=0.8, subsample=0.9,
  min_child_samples=20, max_bin=255, n_estimators=200`, `deterministic=True, force_row_wise=True,
  num_threads=4`. The script imports `fit_lgb`, `balanced_weights`, `as_categorical` and
  `load_fe1_module` from `baseline_model.py`, so the code path is shared, not re-typed.
* **B** adds the **33 FE2 `KEEP`** columns from `work/features/fe2_encounter.parquet`
  (manifest `work/features/fe2_manifest.csv`), aligned on `ship_id`, in the FE1 row order. NaN is
  kept: ships with no encounter stay missing (~92.17 % of TRAIN ships have no encounter), never
  imputed, so LightGBM can split "no encounter" apart from "encounter at distance 0". The 21 Group
  6 `DROP` columns are asserted out (hard set-intersection guard).
* **C** adds the **7 FE2 `RELATIVISE`** columns (`enc_max_duration_h`, `st_partner_duration_h`,
  `st_partner_rel_sog`, `enc_rel_sog_mean`, `enc_depth_m_mean`, `enc_episodes_0p5km`,
  `enc_episodes_0p2km`) through `g6_relativise()`, a **LABEL-FREE per-sea/per-fold rank transform**
  (§3). No Group 6 DROP, no Group 8, no FE1 DROP anywhere. Trained column counts are
  108 / 141 / 148 and are asserted at run time.

## 3. The Group 6 relativisation transform (label-free, fitted inside the fold)

`g6_relativise(frame, train_mask, feats, domain)` mirrors `fe1.fold_relativise()`:

* For each feature and each sea `d` (AS = 0, BB = 1):
  * **AS reference**: the 101 empirical quantiles of the column over **this outer fold's training
    AS ships only** — the 5,000 validation ships' AS rows never enter the fit.
  * **BB reference**: the 101 quantiles over **all BB rows** (the label-free
    unlabelled+test pool), exactly as FE1 does.
  * Finite values are mapped by piecewise-linear interpolation of that quantile grid into
    `[0, 1]`; **NaN is preserved** (residual NaN stays NaN — no imputation).
* Quantiles are monotonised (`np.maximum.accumulate`) with a 1e-12 staircase so interpolation is
  strictly defined.
* No global full-train fit is performed. No label is read by the transform: the AS reference is
  selected by fold membership, the BB reference by the domain flag, both label-free.

## 4. Per-fold metrics

| fold | A macro-F1 | B macro-F1 | C macro-F1 | A acc | B acc | C acc |
|---|---|---|---|---|---|---|
| 0 | 0.3291 | **0.3385** | 0.3332 | 0.4688 | 0.4684 | 0.4646 |
| 1 | 0.3460 | 0.3419 | **0.3547** | 0.4742 | 0.4666 | 0.4774 |
| 2 | **0.3423** | 0.3314 | 0.3351 | 0.4718 | 0.4656 | 0.4682 |
| 3 | 0.3105 | **0.3202** | 0.3167 | 0.4562 | 0.4574 | 0.4548 |
| 4 | 0.3160 | **0.3198** | 0.3104 | 0.4586 | 0.4646 | 0.4622 |

No fold carries the comparison: B wins 3/5 folds, C wins 1/5, A wins 1/5, and the within-fold
spread (±0.02) is much larger than the pooled A→B delta (+0.0018). `g6_fold_metrics.csv` has the
machine-readable version.

## 5. Per-class deltas (F1 and recall; full table in `g6_per_class.csv`)

TARGETED PAIRWISE / RARE CLASSES

| class | n | A F1 | B F1 | C F1 | ΔF1 B | ΔF1 C | Δrecall B | Δrecall C |
|---|---|---|---|---|---|---|---|---|
| `fuel_transfer` | 634 | 0.3107 | 0.3093 | **0.3134** | −0.0014 | +0.0027 | −0.0032 | +0.0015 |
| `catch_transshipment` | 595 | **0.2726** | 0.2640 | 0.2404 | −0.0086 | **−0.0322** | −0.0084 | −0.0252 |
| `rescue_assist` | 97 | 0.1311 | 0.1789 | **0.1951** | **+0.0478** | **+0.0640** | +0.0309 | +0.0412 |
| `identity_swap` | 78 | 0.0500 | **0.0741** | 0.0500 | **+0.0241** | 0.0000 | +0.0129 | 0.0000 |
| `at_anchor` | 2837 | 0.6149 | 0.6163 | **0.6217** | +0.0014 | +0.0068 | −0.0011 | +0.0095 |
| `rendezvous_wait` | 1009 | **0.2950** | 0.2765 | 0.2920 | **−0.0185** | −0.0030 | −0.0138 | −0.0049 |
| `drifting_breakdown` | 757 | 0.3163 | 0.3246 | **0.3223** | +0.0083 | +0.0060 | +0.0106 | +0.0053 |

OTHER MOVERS WORTH NAMING: `unlicensed_fishing` **+0.0275 F1 / +0.0367 recall** in C;
`tanker_transit` +0.0074/+0.0045; `trawling` +0.0039/0.0000; `purse_seining` +0.0039 in C.
Degradations: `mpa_fishing` −0.0107 (B) / −0.0150 (C), `longlining` −0.0135 (B) / −0.0088 (C),
`going_dark` −0.0096 (C), `gps_spoofing` −0.0077 (B) / −0.0079 (C), `cargo_transit` −0.0055 (B).

READING: the block is not a uniform upgrade. It buys `rescue_assist` (11 vs 8 of 97 in B, 12 in C),
`identity_swap` (3 vs 2 of 78 in B), `unlicensed_fishing` and `drifting_breakdown`, and pays for
them in `catch_transshipment` (134 vs 149 correct in C; its longlining confusion rises 113→125→136)
and in `rendezvous_wait`. The rescue-assist gain is real but rests on **97 ships** — one ship is
0.01 recall — so it is not a stable basis for shipping a whole block.

### at_anchor / rendezvous_wait / drifting_breakdown triangle (counts, `g6_pairwise_confusion.csv`)

| true → pred | A | B | C |
|---|---|---|---|
| at_anchor → at_anchor | 1912 | 1909 | **1939** |
| at_anchor → rendezvous_wait | **467** | 486 | 455 |
| at_anchor → drifting_breakdown | 250 | **243** | 238 |
| rendezvous_wait → rendezvous_wait | **264** | 250 | 259 |
| rendezvous_wait → at_anchor | **612** | 613 | 599 |
| rendezvous_wait → drifting_breakdown | 47 | 55 | 57 |
| drifting_breakdown → drifting_breakdown | 220 | **228** | 224 |
| drifting_breakdown → at_anchor | 424 | **414** | 429 |
| drifting_breakdown → rendezvous_wait | 15 | 17 | **10** |

C recovers 27 more `at_anchor` ships and 12 fewer anchor→rendezvous mistakes, but the dominant
error direction (rendezvous_wait → at_anchor, 599–613 ships) is essentially unchanged. The
triangle is **not** what Group 6 fixes; thresholds / cost-sensitive decisions are the right tool.

## 6. Paired ship-level bootstrap (1,000 resamples, SEED=20261210)

Resample the 25,000 TRAIN ships with replacement; recompute macro-F1 for each variant on the same
resampled ship set; delta = variant − reference. Percentile 2.5 / 97.5 interval.

| comparison | delta mean | 95 % CI | P(delta ≤ 0) |
|---|---|---|---|
| B − A | +0.0020 | **[−0.0047, +0.0091]** | 0.277 |
| C − A | +0.0016 | **[−0.0047, +0.0079]** | 0.314 |
| C − B | −0.0004 | [−0.0068, +0.0057] | 0.545 |

Neither augmented variant's interval excludes 0, and C−B is essentially flat. `g6_bootstrap.csv`
has the machine-readable table.

## 7. Decision and recommendation

The pre-registered rule (spec item 6) says: use Group 6 only if (i) the standard OOF macro-F1 delta
is positive **and** its bootstrap interval excludes 0, **or** (ii) it materially improves the
targeted rare classes **without degrading the rest**.

* (i) fails: +0.0018 / +0.0015 with CIs spanning zero (B/C deltas are within ±0.005 at 95 %).
* (ii) fails: `rescue_assist` (+0.064 F1 in C) and `identity_swap` (+0.024 in B) improve, but
  `catch_transshipment` loses 0.032 F1 / 2.5 recall points in C, and `mpa_fishing`,
  `longlining`, `going_dark`, `gps_spoofing` and `rendezvous_wait` all degrade. The rule requires
  no degradation elsewhere.

**Recommendation: keep FE1-only (LGBM-A, 0.3294) as the main model and do not ship Group 6.**
Spend Section 5 on the things the ablation points at instead: per-class thresholds and dedicated
binary detectors for `rescue_assist` (97 ships), `fuel_transfer` (634), `catch_transshipment`
(595) and `identity_swap` (78), and on the anchor/wait/breakdown decision boundary, where the
dominant confusion (rendezvous_wait → at_anchor, ~600 ships) survives every feature variant.

If a future task wants a narrow Group 6 use, the only defensible form is a **side detector** for
`rescue_assist`/`unlicensed_fishing` — it must still be refit per fold under E2 and must not enter
the main multiclass matrix (it would take `catch_transshipment` and `mpa_fishing` down with it).

## 8. Determinism — two consecutive full runs, byte-identical

Two complete `uv run work/scripts/g6_ablation.py` runs (~2 min 30 s each) produced identical MD5s
for every artefact, including all three OOF probability parquets and the log:

| artefact | MD5 |
|---|---|
| `g6_oof_probs_a.parquet` | `11fd47bcfbe2a81eacc82bc0d8b5159c` |
| `g6_oof_probs_b.parquet` | `5422b17a5bb06e05b62f9ffd9c442b2e` |
| `g6_oof_probs_c.parquet` | `fdc33dd8d0ad386ca106f456750a9649` |
| `g6_metrics.csv` | `dcb85e55a1fadc1e3a49fe465cf80de6` |
| `g6_per_class.csv` | `cf708d00476cc65dbaffd9b2f6948c0d` |
| `g6_fold_metrics.csv` | `601aacc60ad2f3c14d22e9ab6fdf67bb` |
| `g6_bootstrap.csv` | `6ff3da5355843e1c04fda4f3ada32f39` |
| `g6_confusion_a/b/c.csv` | `8845e7e3…` / `e3df0fed…` / `7d777912…` |
| `g6_pairwise_confusion.csv` | `46341d7e509d7eefaa640c3ec3b594e8` |
| `g6_ablation_output.txt` | `5563424f9cd2f51e4b9e02b7ac312195` |

LGBM is pinned `deterministic=True, force_row_wise=True, num_threads=4`, there is no wall-clock
string in any output, class weights are deterministic, and the quantile transform is a pure
function of the fold. No timestamps are written.

## 9. Saved OOF probabilities (label-free features · TRAIN-only labels)

| path | content | tracking |
|---|---|---|
| `work/reports/g6_oof_probs_a.parquet` | 25,000 × 22: `ship_id, fold, y, pred, p_<class>` for A | gitignored (regenerable, like `baseline_oof_probs.parquet`) |
| `work/reports/g6_oof_probs_b.parquet` | same for B | gitignored |
| `work/reports/g6_oof_probs_c.parquet` | same for C | gitignored |

**Note:** the *features* are label-free (FE1 + FE2 both never read a label); the `y`/`pred`/`p_*`
columns are TRAIN-only supervision and evaluation artifacts produced under W-ABL-1. They are
**diagnostic** outputs — they must never be imported as features, priors or thresholds, and no test
row exists in them (`n=25,000`, TRAIN ships only). Deterministic and regenerable from the committed
script; kept out of git exactly as the baseline probability parquets are.

## 10. FE2 documentation corrections folded in (spec item 7)

1. **AS–BB wording.** `FE2_report.md` §1/§6 and `FE2_FIX_report.md` §5.4 previously said an AS
   ship's features "may be computed from a BB partner's pings" / that a partner "may belong to
   unlabelled or test". That is wrong: the two seas are geographically disjoint and the shipped
   episode table contains **zero AS–BB pairs**. Measured split composition of the 102,278 episodes:
   train↔train 21,818; test↔unlabelled 34,733; test↔test 12,668; unlabelled↔unlabelled 33,059;
   train↔BB **0**. The corrected text states that TRAIN (AS) features come only from TRAIN ships
   and the only cross-split pairs are BB test↔unlabelled/test (which never enter a TRAIN row).
   *CORRECTION (PAIRWISE review, 2026-12-11): the count first printed here — 17,407 — covered
   only the pairs whose canonical `a_ship` is the test ship; adding the mirrored direction
   (`a_ship` unlabelled, 17,326) gives the correct cross-split total **34,733**, and the four
   components now sum to the 102,278 episode total.*
2. **Degeneracy table 4 vs 7/8.** The FE2-FIX "non-zero ships" column was counted on `> 0`, which
   understates signed columns. Corrected `!= 0` counts: `enc_stitch_gain_max_m` **7** (was 4),
   `enc_stitch_gain_mean_m` **8** (was 4), `enc_stitch_gain_abs_max_m` 8 (unchanged), and the
   three draught columns 7 (unchanged). `FE2_FIX_report.md` now labels the count `!= 0`, states the
   gate is applied on `!= 0`, and keeps the decisions: all six stay below the 65-ship (0.1 %) line
   and remain **DROP**.

## 11. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1 as-of** | **PASS (inherited, no new join)** | This task performs no side-table join. The Group 6 block is built by `fe2_encounter.py` from the three ping files + static `vessels.csv` only; no `port_calls`, `licences`, `registry_history` or destination is read, so there is nothing post-track to date-filter. |
| **E2 nested cross-fitting** | **PASS for this ablation's scope** | Outer folds = C1 primary (ship-level SGKF, encounter components kept together by C1). Every fold-fitted artifact is refit inside the outer training fold: FE1 RELATIVISE quantiles, G6 RELATIVISE quantiles (AS reference = train-fold ships only, BB = label-free pool), and class-balanced weights. No hyperparameter or threshold is tuned; argmax only. A validation row never contributes to its own prediction. |
| **E3 pair-label discipline** | **PASS** | No pair label exists or is read. FE2 uses partner pings + static registry `vessel_type` only, never a partner label. Encounter components stay in one fold via C1; grouping logged in `c1_folds_primary.csv`. |
| **E4 reproducibility** | **PASS** | `uv run` on the repo-local `.venv`, SEED=20261210, two byte-identical full runs (§8), stray `-l` removed, code + report + specs committed. |
| **E5 Kaggle privacy** | **PASS (not exercised)** | No Kaggle upload, no external AIS data, no AIS-pretrained weights, no token. |
| **E6 sentinels** | **PASS (inherited)** | `heading=511`, `rot=-128`, `nav_status=15` are masked inside FE2 before kinematics; this task consumes the masked features. |
| **E7 duplicates** | **PASS (inherited)** | FE2 collapses exact `(ship_id, ts)` duplicates and uses one deterministic row per `(ship_id, 10-min bucket)`; encounter counts are not inflated by duplicates. |
| **E8 weights/thresholds** | **PASS** | Class-balanced sample weights computed from each training fold (`balanced_weights`), no empirical-prior weighting, no label smoothing, no threshold tuning; argmax. |
| **E9 submission/leaderboard** | **PASS** | `sample_submission.csv` and the leaderboard are never read; no test ship is trained on or hand-labelled; `outputs/submission.csv` untouched. |
| **E10 audit** | **PASS** | This table; labels TRAIN-only under W-ABL-1; all features label-free; no new label-derived artifact beyond OOF evaluation probabilities (§9). |

## 12. W-ABL-1 — TRAIN-only label use for the ablation

**What:** `work/scripts/g6_ablation.py` reads `train_labels.csv` for exactly two things — (i) the
supervised target for the OOF LGBM-A fits, and (ii) the evaluation reference for macro-F1 /
accuracy / per-class / bootstrap. **Scope and guarantees:** labels are **TRAIN-only** (25,000
ships); no unlabelled/test ship is labelled, pseudo-labelled or hand-labelled; no label-derived
feature, prior, threshold or model input is produced (the Group 6 block and the `g6_relativise`
transform are label-free); class weights are fold-internal; the OOF probability files are
diagnostic and must never be imported as features (§9); `sample_submission.csv`, the leaderboard,
external data and the Kaggle token are never used; the existing submission is not modified.
**Status:** recorded waiver, scoped to this ablation.

## 13. Artefacts

* `work/scripts/g6_ablation.py` — the ablation (A/B/C, label-free G6 transform, bootstrap).
* `work/reports/g6_ablation_output.txt` — verbatim log, all self-checks PASS.
* `work/reports/g6_metrics.csv`, `g6_per_class.csv`, `g6_fold_metrics.csv`, `g6_bootstrap.csv`,
  `g6_confusion_a/b/c.csv`, `g6_pairwise_confusion.csv` — tracked.
* `work/reports/g6_oof_probs_a/b/c.parquet` — 25,000 × 22 each, gitignored (regenerable).
* `work/reports/FE2_report.md`, `work/reports/FE2_FIX_report.md` — AS–BB and degeneracy
  corrections (§10).
* `work/INDEX.md` — rows for this task.
