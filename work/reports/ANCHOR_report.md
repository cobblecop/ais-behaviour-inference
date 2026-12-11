# ANCHOR — targeted at_anchor / loiter / drift / fuel submodel

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210` everywhere
**Env:** repo-local `.venv` via `uv run`
**Status:** **evaluated, NOT adopted.** The nested 4-class `at_anchor` specialist improves the base
slightly (**0.3791 → 0.3801**, Δ +0.0010) and lifts three of the four target classes, but the
paired-bootstrap 95% CI is **[−0.00011, +0.00234]** (includes 0) and the result is below the
current Section 5 tuned submission (**0.3844**). Per the adoption rule, **no
`outputs/submission_anchor.csv` was written** and `outputs/submission.csv` was never touched. No
data, label, or submission was modified.

---

## Candidate set

Base ensemble-add OOF (`ensemble_add_weighted_oof_probs.parquet`, 0.3791). Candidate = TRAIN ships
whose base argmax is `at_anchor`:

- **3,795** train candidates of 25,000; true labels among the four targets:
  `at_anchor` 2,240, `rendezvous_wait` 610, `drifting_breakdown` 461, `fuel_transfer` 396,
  other 88 (the base leaks 1,467 of them, matching the 1,447 error-sink estimate).

## Specialist

4-class LightGBM (at_anchor, rendezvous_wait, drifting_breakdown, fuel_transfer), class-balanced
weights × CONFLEARN `soft_weight`, fixed 200 trees / lr 0.10 / 15 leaves, `deterministic=True`,
no outer early stopping. Features: FE1 53 KEEP + 55 REL (per-fold `fold_relativise`) + Group 6
33 KEEP + 7 REL (per-fold `g6_relativise`, label-free), aligned on `ship_id`. No Group 8 / DROP
column enters the matrix (asserted).

## Correction and nested table

Blend on candidate ships only: `P' = (1−α)·P_base + α·P_specialist`, with the specialist's 4
classes expanded into the 18-class simplex. α is tuned **on the other C1 folds** (inner
leave-one-fold-out: specialist refit without the inner fold; α chosen by macro-F1 over the pool)
and applied to the held-out fold.

| fold | candidates | α | base | corrected | Δ |
|---:|---:|---:|---:|---:|---:|
| 0 | 775 | 0.2 | 0.3834 | 0.3849 | +0.0015 |
| 1 | 777 | 0.6 | 0.3991 | 0.3981 | −0.0010 |
| 2 | 753 | 0.2 | 0.3813 | 0.3826 | +0.0013 |
| 3 | 727 | 0.4 | 0.3644 | 0.3660 | +0.0016 |
| 4 | 763 | 0.7 | 0.3597 | 0.3615 | +0.0018 |
| **OOF** | 3,795 | — | **0.3791** | **0.3801** | **+0.0010** |

**Paired bootstrap (1,000 resamples, seed 20261210) vs base:** Δ **+0.00105**, CI
**[−0.00011, +0.00234]**, p(Δ>0) = 0.959 → CI includes zero (a near-miss, not significant).

## Per-class effect (TRAIN OOF)

| class | n | base F1 | corrected F1 | Δ |
|---|---:|---:|---:|---:|
| at_anchor | 2837 | 0.6755 | 0.6623 | −0.0132 |
| rendezvous_wait | 1009 | 0.3499 | 0.3625 | **+0.0126** |
| drifting_breakdown | 757 | 0.3456 | 0.3561 | **+0.0105** |
| fuel_transfer | 634 | 0.3479 | 0.3562 | **+0.0083** |

The correction moves the intended mass (confusion, target 4×4, base → corrected): true
`at_anchor` predicted `rendezvous_wait` 350 → 397, `drifting_breakdown` 130 → 164,
`fuel_transfer` 77 → 99; true `at_anchor` recall falls 2240 → 2137. Net macro gain is small
because `at_anchor` is the largest class and loses more absolute F1 than the three smaller
classes gain.

**Comparison:** base **0.3791** < anchor-corrected **0.3801** < current Section 5 tuned
**0.3844**. The Section 5 per-class multipliers already recover much of the same signal (they
down-weight `at_anchor` and up-weight `drifting_breakdown`, with the rescue boost lifting
`rescue_assist`), so stacking the specialist on top is not additive enough to justify a
submission.

## Adoption decision

Rule (from the spec): adopt only if the nested OOF improves **with a CI excluding 0**, or the four
target classes improve materially without broad degradation. Here the CI includes 0 and the
combined result is below the live Section 5 submission (0.3844), so **rejected**. The integration
rule that *would* have been used is documented for reproducibility: candidate ships only
(base test argmax `at_anchor`), `P' = (1−ᾱ)·P_base + ᾱ·P_4class` with ᾱ = median fold α (0.4),
specialist retrained on all 3,795 train candidates, writing `outputs/submission_anchor.csv` — not
executed.

## Determinism

Two full runs of `anchor_submodel.py`; all five tracked CSVs are **byte-identical** (md5 checked
with `md5sum -c`): `anchor_metrics.csv`, `anchor_target_class.csv`, `anchor_confusion.csv`,
`anchor_bootstrap.csv`, `anchor_alphas.csv`. All models are seed-pinned, `deterministic=True`, no
early stopping; inputs are md5-logged.

## E1–E10 audit (ANCHOR scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **N/A** | no new feature built from raw pings; frozen FE1/G6 artifacts only |
| E2 nested cross-fitting | **PASS** | specialist and α fitted on folds ≠ k (inner leave-one-fold-out); fold k scored only with the outer model/α |
| E3 pair-label discipline | **PASS (N/A)** | Group 6 encounter features are label-free; no partner label used |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run byte-identical; stray `-l` ignored |
| E5 Kaggle privacy | **N/A — waived (W-ANCHOR-1)** | no upload, no token, no external data |
| E6 mask sentinels | **N/A** | inherited from frozen FE1 |
| E7 duplicate aggregates | **N/A** | inherited from frozen pipeline |
| E8 balanced weights | **PASS** | balanced × soft_conflict weights; per-class α blend; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | `sample_submission.csv` only read if a submission were written (its labels never used); not written |
| E10 audit + waivers | **PASS** | this section; W-ANCHOR-1 |

**Waiver W-ANCHOR-1 (E5/E10):** no Kaggle dataset/notebook, token, or external AIS data touched;
only committed artifacts + `train_labels.csv` (target) were read. The candidate submission was
correctly withheld.

## Deliverables

| path | content |
|---|---|
| `work/scripts/anchor_submodel.py` | specialist + nested α tuning + (guarded) submission writer |
| `work/reports/anchor_metrics.csv` | base / corrected / delta / Section 5 reference |
| `work/reports/anchor_target_class.csv` | per-class P/R/F1 for the four targets |
| `work/reports/anchor_confusion.csv` | 4×4 base vs corrected confusion counts |
| `work/reports/anchor_bootstrap.csv` | paired bootstrap Δ (1,000, seed 20261210) |
| `work/reports/anchor_alphas.csv` | per-fold α and fold base/corrected |
| `work/reports/anchor_output.txt` | run transcript |
| `work/reports/ANCHOR_report.md` | this report |