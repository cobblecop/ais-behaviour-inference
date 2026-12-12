# HIERARCHY — grouped stationary / fishing specialists (nested C1 evaluation)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210` everywhere
**Env:** repo-local `.venv` via `uv run` (LightGBM 4.7.0)
**Status:** **evaluated, NOT adopted.** The nested correction moves the frozen base from **0.3791 to
0.3794** (Δ +0.0003, paired-bootstrap 95% CI **[−0.00162, +0.00221]**, spans 0). Carrying the
corrected probabilities through the *same* nested Section 5 tuner gives **0.3838**, i.e. **−0.0006
below the live Section 5 reference 0.3844** (CI **[−0.00384, +0.00197]**, p(Δ>0) = 0.344). Per the
adoption rule **no `outputs/submission_hier.csv` was written** and `outputs/submission.csv` was
never touched. No data, label, or submission was modified.

---

## 1. Candidate sets (from BASE argmax — predictions, not labels)

Base = `work/reports/ensemble_add_weighted_oof_probs.parquet` (nested ensemble-add, **0.3791**,
reproduced to 5e-5 from the frozen parquet). Candidate membership uses the base **argmax**, never
the label, so it is identical on OOF and on test.

| group | classes | candidates | share | true labels inside group | true outside |
|---|---|---:|---:|---:|---:|
| STATIONARY | at_anchor, rendezvous_wait, drifting_breakdown, fuel_transfer | **5,228** | 20.9 % | 5,060 | 168 |
| FISHING | trawling, longlining, purse_seining, research_survey, mpa_fishing, unlicensed_fishing | **10,165** | 40.7 % | 9,181 | 984 |

The two sets are **disjoint** (asserted). 9,607 train ships are non-candidates and keep their base
probabilities untouched. True-label composition (`hier_candidates.csv`):
stationary = at_anchor 2,797 · rendezvous_wait 969 · drifting_breakdown 697 · fuel_transfer 597;
fishing = trawling 3,314 · longlining 1,997 · purse_seining 1,695 · research_survey 1,024 ·
mpa_fishing 500 · unlicensed_fishing 651.

## 2. Specialists

Multiclass LightGBM, **class-balanced weights × CONFLEARN `soft_weight`**, fixed 200 iterations
(lr/leaves per config), `deterministic=True`, **no outer early stopping**. Rows whose label lies
outside the specialist's group are dropped from its target (168 stationary / 984 fishing rows); the
base keeps their probability mass.

Feature matrix per outer fold = FE1 **53 KEEP + 55 RELATIVISE** (`fold_relativise`, AS statistics
from the fold's training ships only, BB from the label-free pool) + Group 6 **33 KEEP + 7
RELATIVISE** (`g6_relativise`) = **148 columns**. The DROP sets of both manifests are hard-asserted
absent, and no Group 8 / learned-block column enters any matrix.

Pre-registered configs `leaves15` (200×0.10, 15 leaves) and `leaves31` (200×0.07, 31 leaves); the
choice **is nested** — per outer fold the config with the lower mean inner-leave-one-fold-out
multiclass logloss over the group's own labels wins. `leaves15` won **10/10** folds (stationary
1.1228–1.1415 vs 1.1357–1.1499; fishing 1.2460–1.2625 vs 1.2513–1.2685).

Specialist-alone accuracy on the held-out fold's group candidates (rows whose label is in the
group), **nested** (`hier_specialist.csv`):

| fold | group | n | specialist-only acc | base acc, same rows | mean max prob |
|---:|---|---:|---:|---:|---:|
| 0 | stationary | 1,003 | 0.5723 | 0.5703 | 0.6943 |
| 1 | stationary | 1,009 | 0.5699 | **0.5788** | 0.6956 |
| 2 | stationary | 1,013 | 0.5696 | **0.5805** | 0.7046 |
| 3 | stationary | 1,017 | 0.5654 | 0.5615 | 0.6960 |
| 4 | stationary | 1,018 | 0.5609 | **0.5815** | 0.6974 |
| 0 | fishing | 1,842 | 0.5190 | 0.5152 | 0.6889 |
| 1 | fishing | 1,836 | 0.5240 | 0.5191 | 0.6728 |
| 2 | fishing | 1,818 | 0.5204 | 0.5193 | 0.6737 |
| 3 | fishing | 1,856 | 0.5199 | 0.5048 | 0.6699 |
| 4 | fishing | 1,829 | 0.5320 | 0.5183 | 0.6699 |

The fishing specialist is consistently (if marginally) ahead of the base on the same rows; the
stationary specialist is **not** (−0.002 to −0.021 on 3 of 5 folds) — the 148-column FE1+G6 matrix
already carries the anchor/loiter/drift physics, so a fresh 4-class model mostly re-learns it.

### Requested feature families — coverage note (honest gap)

The brief names families rather than columns. What actually exists in the frozen, label-free
matrices and was consumed:

- **stationary:** distance-to-port / anchorage `dist_anchorage_km`, `dist_commercial_port_km`,
  `days_since_prior_port_call`, `last_port_same_sea`; depth `depth_mean/std/step_abs`; current
  alignment `cur_along_cog`, `current_dir_cos/sin`, `sog_over_current`; kinematics/nav_status
  `anchor_swing_m`, `nav_anchor_moving_share`, `nav_underway_still_share`, `loiter_far_share`,
  `slow_without_fishing_nav`; plus Group 6 encounter context.
- **fishing:** licence / sector / recency `licence_cover_share`, `licence_expired_share`,
  `licence_has_any`, `licence_n_gears`, `licence_n_sectors`, `licence_other_sector_share`,
  `licence_out_of_grid_share`, `dist_fishing_port_km`, `days_since_prior_port_call`; gear match only
  as `licence_n_gears` (there is **no per-gear licence-vs-activity match column**); depth/current as
  above; ship-type and sector context from Group 6 (`st_partner_is_fishing`, `enc_shared_slow_frac`,
  …).
- **Explicit survey-line / loop / set-soak-haul kinematics are NOT in FE1.** The proxies used are
  `straightness`, `turn_signed_sum`, `extent_km2`, `gross_km`, `anchor_swing_m`,
  `slow_without_fishing_nav`, `night_slow_share`, `day_slow_share`, and the Group 6 shared-slow
  ratios. No new raw-ping feature was built (E1 as-of discipline); this gap is the most plausible
  reason the fishing specialist does not separate `research_survey` / `mpa_fishing` better.

## 3. Correction and nested table

Candidate ships only: `P'[c] = (1−α_c)·P_base[c] + α_c·P_specialist[c]` for `c` in the group's
classes, row renormalised to the 18-class simplex; α_c ≥ 0 **per class**, tuned by alternating
coordinate ascent (2 rounds, grid 0.0…1.0 step 0.1) on the pool macro-F1, using inner
leave-one-fold-out specialist probabilities for the pool and applied to the held-out fold (E2).

Per-fold α (`hier_alphas.csv`; 0.0 = specialist ignored for that class):

| fold | at_anchor | rendezvous_wait | drifting_breakdown | fuel_transfer | trawling | longlining | purse_seining | research_survey | mpa_fishing | unlicensed_fishing |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 0.0 | 0.0 | 0.0 | 0.2 | 0.0 | 0.2 | 0.1 | **0.9** | **0.7** | 0.0 |
| 1 | 0.0 | 0.3 | 0.3 | 0.0 | 0.0 | 0.0 | 0.1 | 0.1 | 0.3 | 0.0 |
| 2 | 0.1 | 0.0 | **0.7** | 0.0 | 0.0 | 0.2 | 0.4 | 0.3 | 0.0 | 0.0 |
| 3 | 0.0 | 0.0 | 0.5 | 0.0 | 0.1 | 0.0 | 0.3 | 0.0 | 0.3 | 0.5 |
| 4 | 0.1 | 0.4 | 0.5 | 0.1 | 0.0 | 0.1 | 0.0 | 0.0 | 0.0 | 0.0 |

| fold | candidates (stat/fish) | base | corrected | corr + Section 5 tuner | Section 5 tuner on base |
|---:|---:|---:|---:|---:|---:|
| 0 | 1,039 / 2,050 | 0.3834 | 0.3823 | 0.3825 | 0.3848 |
| 1 | 1,044 / 2,024 | 0.3991 | 0.3999 | 0.4077 | 0.4098 |
| 2 | 1,051 / 2,008 | 0.3813 | 0.3810 | 0.3840 | 0.3838 |
| 3 | 1,046 / 2,063 | 0.3644 | 0.3655 | 0.3667 | 0.3694 |
| 4 | 1,048 / 2,020 | 0.3597 | 0.3605 | 0.3679 | 0.3654 |
| **OOF** | 5,228 / 10,165 | **0.3791** | **0.3794** | **0.3838** | **0.3844** |

The `corr + Section 5 tuner` column reuses `section5_tune.py` verbatim (per-class multipliers on a
15-point geometric grid 0.4–2.5 with log-space L2 shrinkage 0.02, 4 coordinate-ascent rounds, plus
the rescue_assist OVR alpha), fit on folds ≠ k on the **corrected** probabilities. Running the same
tuner on the base probabilities reproduces the live reference exactly (**0.3844**), so the
comparison is like-for-like.

**Paired bootstrap (1,000 resamples, seed 20261210):**

| comparison | Δ | 95 % CI | p(Δ>0) |
|---|---:|---|---:|
| corrected vs base | +0.00026 | [−0.00162, +0.00221] | 0.613 |
| corr+Section 5 vs Section 5 | **−0.00070** | [−0.00384, +0.00197] | 0.344 |
| corr+Section 5 vs base | +0.00466 | [+0.00122, +0.00837] | 0.993 |

## 4. Per-class and confusion deltas

Full 18-class table in `hier_per_class.csv` (columns: base → corrected → corr-tuned, last delta
vs the Section 5 tuned F1). Target groups:

| class | n | base | corrected | corr+Section 5 (Δ vs S5) |
|---|---:|---:|---:|---:|
| at_anchor | 2,837 | 0.6755 | 0.6758 | 0.6598 (+0.0064) |
| rendezvous_wait | 1,009 | 0.3499 | **0.3544** | 0.3781 (−0.0001) |
| drifting_breakdown | 757 | 0.3456 | **0.3473** | 0.3535 (−0.0027) |
| fuel_transfer | 634 | 0.3479 | **0.3494** | 0.3444 (−0.0045) |
| trawling | 3,466 | 0.6617 | **0.6639** | 0.6628 (+0.0005) |
| longlining | 2,086 | 0.3438 | 0.3427 | 0.3633 (−0.0012) |
| purse_seining | 1,723 | 0.7269 | 0.7258 | 0.7153 (−0.0012) |
| research_survey | 1,090 | 0.1912 | **0.1836** | 0.1887 (−0.0034) |
| mpa_fishing | 542 | 0.2009 | 0.2023 | 0.1947 (−0.0013) |
| unlicensed_fishing | 708 | 0.2679 | 0.2678 | 0.2736 (+0.0026) |

The correction moves real mass in the intended direction but not enough: mean in-group F1 change
is **+0.0042 stationary / +0.0010 fishing** at the corrected stage, and after the Section 5 tuner
the two groups are **+0.0042 / +0.0010** vs the base but **−0.0002 / −0.0007** vs Section 5. The
dominant error sinks are unchanged in kind (`hier_confusion.csv`):

- **stationary, base → corrected:** true at_anchor→rendezvous_wait 350→348, →drifting_breakdown
  130, →fuel_transfer 77; true rendezvous_wait→at_anchor 610→609; true drifting_breakdown→at_anchor
  461; true fuel_transfer→at_anchor 396→397. In-group errors 2,153 → 2,146 (of 5,060 in-group
  candidates). The `at_anchor` gravity well survives — the anchor specialist already measured this
  and the Section 5 multipliers attack it more directly.
- **fishing, base → corrected:** trawling→longlining 448→452, trawling→research_survey 368→374;
  longlining→purse_seining 547 (unchanged), purse_seining→longlining 318 (unchanged);
  research_survey→trawling 363→361 and →unlicensed_fishing 140→131. In-group errors 4,450 → 4,448
  (of 9,181). `purse_seining` and `longlining` are separated at 0.73/0.34 F1 and the specialist does
  not move their mutual confusion.
- **cross-group leakage:** the correction keeps candidate mass inside its group (0 stationary and
  11 fishing candidates predicted outside their group). The Section 5 tuner, applied afterwards,
  moves 16 stationary and 2 fishing candidates across group boundaries — a tuner artefact, not a
  specialist one.

Specialist probabilities are well-peaked (mean max prob 0.67–0.70) and the specialist's own
accuracy is essentially the base's on the same rows, so α_c mostly reallocates mass between the same
argmax and near-ties: the correction is a **ranking/threshold** effect, not a new signal.

## 5. Adoption decision and integration rule

Spec rule: adopt only if the nested OOF beats **0.3844** with a CI excluding 0, or the two target
groups improve materially without broad degradation.

- corr+Section 5 = **0.3838 < 0.3844**; CI vs Section 5 **[−0.00384, +0.00197]** includes 0.
- Target-group gains are **immaterial and not free**: +0.0042 (stationary) / +0.0010 (fishing) at
  the corrected stage, with `research_survey` losing 0.0076 F1 and rare-class F1 flat.
- ⇒ **REJECTED.** No candidate submission was written.

For reproducibility the integration rule that *would* have been used is documented (implemented and
guarded in the script, not executed): candidates = test base argmax in the group; per-class
ᾱ = fold median; specialists retrained on all train candidates with the fold-modal config;
corrected test probabilities then multiplied by the fold-median Section 5 multipliers plus the
fold-median rescue alpha; ids ordered by `sample_submission.csv`; write
`outputs/submission_hier.csv` only after asserting 15,000 rows / unique ids == sample ids / 18 exact
label spellings / no NaN. It would not have overwritten `outputs/submission.csv`.

## 6. Determinism

All specialists are seed-pinned with `deterministic=True`, `force_row_wise=True`, no early stopping;
the tuner is deterministic with fixed grids, fixed sweep order and no random initialisation; the
only RNG is the seed-20261210 bootstrap. **Two full runs** of `hierarchy_specialists.py` (≈4 m 53 s
each) produce **byte-identical** files for all nine tracked outputs (`md5sum -c`: `hier_metrics`,
`hier_candidates`, `hier_specialist`, `hier_alphas`, `hier_fold_metrics`, `hier_per_class`,
`hier_confusion`, `hier_bootstrap`, `hier_output.txt`). Inputs are md5-logged in the transcript.

## 7. E1–E10 audit (HIERARCHY scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS (N/A for new joins)** | no new raw-ping feature; frozen FE1/G6 artefacts only, whose as-of rules are inherited |
| E2 nested cross-fitting | **PASS** | specialist config, per-class α, and the Section 5 multipliers/rescue α are all fitted on folds ≠ k (inner leave-one-fold-out for α); fold k is scored only with the outer model/params |
| E3 pair-label discipline | **PASS (N/A)** | Group 6 encounter columns are label-free; no partner label, no pairwise detector label enters any feature or target |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run byte-identical tracked files; inputs md5-logged |
| E5 Kaggle privacy | **N/A — waived (W-HIER-1)** | no upload, no token, no external data |
| E6 mask sentinels | **N/A** | inherited from the frozen FE1 matrix (NaN preserved, LightGBM-native) |
| E7 duplicate aggregates | **N/A** | inherited from the frozen pipeline |
| E8 balanced weights | **PASS** | class-balanced × `soft_weight`, computed on the training rows only; per-class α ∈ [0,1]; no prior, no label smoothing, no threshold on the test set |
| E9 no sample_submission / leaderboard | **PASS** | `sample_submission.csv` would be read for ids only if a candidate were written; it was not read; no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-HIER-1 |

**Waiver W-HIER-1 (E5/E10):** no Kaggle dataset/notebook, token, or external AIS data was touched —
only committed artifacts plus `train_labels.csv` (supervised target and TRAIN-only evaluation
reference) were read. No test/unlabelled labels exist or were used; partner labels are never
features; no data file was modified and `outputs/submission.csv` was never touched.

## 8. Deliverables

| path | content |
|---|---|
| `work/scripts/hierarchy_specialists.py` | candidate sets + two specialists + nested α tuning + nested Section 5 comparison + guarded candidate writer |
| `work/reports/hier_metrics.csv` | base / corrected / corr+tuned / Section 5 references, deltas, adopted flag |
| `work/reports/hier_candidates.csv` | candidate sizes, share and true-label composition |
| `work/reports/hier_specialist.csv` | per-fold config and specialist-alone vs base accuracy |
| `work/reports/hier_alphas.csv` | per-fold per-class α for both groups |
| `work/reports/hier_fold_metrics.csv` | per-fold base / corrected / corr+tuned / Section 5 macro-F1 |
| `work/reports/hier_per_class.csv` | 18-class P/R/F1 for all four prediction sets |
| `work/reports/hier_confusion.csv` | in-group confusion triangles (base / corrected / corr+tuned) + cross-group leakage |
| `work/reports/hier_bootstrap.csv` | paired bootstrap Δ (1,000, seed 20261210) for three comparisons |
| `work/reports/hier_output.txt` | run transcript |
| `work/reports/HIERARCHY_report.md` | this report |
