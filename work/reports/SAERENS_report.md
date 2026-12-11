# SAERENS — BB class-prior correction from unlabelled data (candidate, rejected)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **EM:** deterministic, SEED-free (fixed 300 iterations / L1 tol 1e-10)
**Status:** **evaluated, REJECTED — degenerate.** The Saerens–Latinne–Decaestecker EM on the
label-free BB (unlabelled) posteriors collapses toward rare/high-entropy classes
(`identity_swap` 0.0031 → **0.5642**, ×181; `rescue_assist` 0.0039 → 0.1036, ×27) while four
common classes go to ~0. Simulated-prior recovery fails (L1 0.266 for the estimated prior, 0.852
for uniform), so the correction is **not adopted**. `outputs/submission.csv` was never touched;
the prior-shifted file exists only as a rejected candidate `outputs/submission_saerens.csv`.
No BB accuracy is claimed (BB has no labels); this is a prior-shift adjustment, not a supervised
gain.

---

## Method

1. **Label-free BB probabilities (25,000 unlabelled ships).** No existing 25k×18 unlabelled
   probability artifact was present (all `*_test_probs.parquet` files cover only the 15,000 test
   ships). Generated with the adopted full-train recipe: `0.35 · soft-vote(lgb_a, lgb_b, xgb) +
   0.65 · CatBoost` (the ensemble-add test-weight analogue), trained on all 25,000 TRAIN rows with
   balanced × `soft_conflict` weights; the unlabelled features are label-free. Saved as
   `work/reports/saerens_unlabelled_probs.parquet` (gitignored).
2. **Saerens EM.** `p_t(y|x) ∝ p_s(y|x) · π_t(y)/π_s(y)`, `π_t ← mean p_t`, 300 fixed iterations
   (no RNG). Source prior `π_s` = TRAIN label distribution (TRAIN-only).
3. **Simulated recovery (deterministic).** On the AS OOF posteriors, importance weights
   `q(y)/π_s(y)` (using TRAIN labels) simulate a target with prior `q`; the weighted EM should
   recover `q`. Tested with `q =` estimated BB prior and `q =` uniform.
4. **Correction (candidate only).** Apply `π_bb/π_s` to the TEST posteriors, then the existing
   Section 5 rule (median per-class multipliers + rescue boost α = 0.4); write
   `outputs/submission_saerens.csv`.

## Estimated BB priors vs AS — degenerate

| class | AS π_s | BB π_bb | ratio |
|---|---:|---:|---:|
| **identity_swap** | 0.00312 | **0.56416** | **×180.8** |
| **rescue_assist** | 0.00388 | 0.10360 | ×26.7 |
| going_dark | 0.02316 | 0.07499 | ×3.24 |
| rendezvous_wait | 0.04036 | 0.06542 | ×1.62 |
| mpa_fishing | 0.02168 | 0.03365 | ×1.55 |
| drifting_breakdown | 0.03028 | 0.03511 | ×1.16 |
| research_survey | 0.04360 | 0.04316 | ×0.99 |
| unlicensed_fishing | 0.02832 | 0.01806 | ×0.64 |
| purse_seining | 0.06892 | 0.04012 | ×0.58 |
| fuel_transfer | 0.02536 | 0.00885 | ×0.35 |
| catch_transshipment | 0.02380 | 0.00787 | ×0.33 |
| sanctions_tanker | 0.01752 | 0.00308 | ×0.18 |
| gps_spoofing | 0.01836 | 0.00194 | ×0.11 |
| **at_anchor** | 0.11348 | ~0 | ×0 |
| **cargo_transit** | 0.17764 | 0 | ×0 |
| **longlining** | 0.08344 | 0 | ×0 |
| **tanker_transit** | 0.13844 | 0 | ×0 |
| **trawling** | 0.13864 | 0 | ×0 |

**Shift:** KL(BB‖AS) = **3.354**, JS = **0.464**, TV = **0.754**. Every large class is driven to
zero and two rare classes absorb the mass — the signature of EM collapse under miscalibrated
posteriors whose error structure is shared across the BB pool (region/domain-carrying biases),
not a genuine prior difference.

## Simulated-prior recovery — fails

| simulation | EM iters | L1(EM, target) | max abs | verdict |
|---|---:|---:|---:|---|
| estimated BB prior | 300 | **0.2660** | 0.0518 | fails |
| uniform | 300 | **0.8519** | 0.2625 | fails |

Even when the target prior is the EM's own output, the AS-OOF EM does not reproduce it (the
remaining error is concentrated in `identity_swap` 0.532 vs 0.564 and `rescue_assist` 0.137 vs
0.104), i.e. the fixed-point is unstable/not reached within 300 iterations for shifts of this
size. Under a uniform target the collapse is worse. The estimator is therefore **not validated**.

## Candidate distribution (rejected)

`outputs/submission_saerens.csv` would assign **9,516** of 15,000 test ships to `identity_swap`
(vs 49 in the live submission) — an implausible, clearly degenerate distribution. It is kept on
disk only as a documented candidate and **must not be submitted**.

Notable candidate counts: identity_swap 9516, going_dark 1290, rendezvous_wait 1028,
rescue_assist 994, drifting_breakdown 678, purse_seining 466, research_survey 462, mpa_fishing
339, unlicensed_fishing 81, fuel_transfer 67, sanctions_tanker 38, catch_transshipment 30,
gps_spoofing 11; at_anchor/cargo_transit/longlining/tanker_transit/trawling 0.

## Recommendation

**Do not adopt.** Keep `outputs/submission.csv` (the Section 5 nested-multiplier submission) as
the live submission. The EM is degenerate (`plausible = False`, `rare_collapse = True`,
`recovery_ok = False`, `recommend_adopt = False`). A prior correction would need better-calibrated
BB posteriors (e.g. domain-aware calibration or per-region priors) and a stability check before it
could be reconsidered; not attempted here.

## Determinism

The EM and the simulated recovery are RNG-free. The full pipeline was run twice; the numeric
artifacts are **byte-identical** across both runs (verified with `md5sum -c`):
`saerens_priors.csv` 1f737c64…, `saerens_shift.csv` 9571b54e…, `saerens_recovery.csv`
287adde3…, `saerens_candidate_distribution.csv` 4ae213ff…,
`outputs/submission_saerens.csv` 73bb5827…, and `saerens_unlabelled_probs.parquet` 29c68b5c….
The initial run's automatic `plausible` flag was too narrow (it only inspected under-shoot of
rare classes and missed the over-shoot collapse); the rule was corrected to flag zeroed classes
and rare-class over-shoot. The numeric outputs are unchanged; the corrected flags are
`plausible=False`, `rare_collapse=True`, `zero_classes=5`, `max_rare_bb_prior=0.564159`,
`recovery_ok=False`, `recommend_adopt=False`.

## E1–E10 audit (SAERENS scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **N/A** | no new feature built; frozen FE1/G6 artifacts only |
| E2 nested cross-fitting | **PASS (N/A)** | EM uses no labels beyond the TRAIN source prior; no train/test leakage; prior estimated from unlabelled posteriors only |
| E3 pair-label discipline | **PASS (N/A)** | no pair labels used |
| E4 reproducibility | **PASS** | code + report + metrics committed; two-run numeric determinism; stray `-l` removed |
| E5 Kaggle privacy | **N/A — waived (W-SAER-1)** | no upload, no token, no external data |
| E6 mask sentinels | **N/A** | inherited from frozen FE1 |
| E7 duplicate aggregates | **N/A** | inherited from frozen pipeline |
| E8 balanced weights | **N/A** | no model retrained for the decision; priors only |
| E9 no sample_submission/leaderboard | **PASS** | sample_submission read only for the `id` column/order of the candidate; its labels never used; no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-SAER-1 |

**Waiver W-SAER-1 (E5/E10):** no Kaggle dataset/notebook, token, or external AIS data touched.
The unlabelled BB probabilities are label-free model outputs; no BB or TEST label was used, and no
BB accuracy claim is made. The degenerate candidate was deliberately withheld from the live
submission.

## Deliverables

| path | content |
|---|---|
| `work/scripts/saerens_prior.py` | label-free BB probs + deterministic EM + simulated recovery + guarded candidate writer |
| `work/reports/SAERENS_report.md` | this report |
| `work/reports/saerens_priors.csv` | AS vs estimated BB priors + ratios |
| `work/reports/saerens_shift.csv` | KL/JS/TV shift |
| `work/reports/saerens_recovery.csv` | simulated-prior recovery (estimated + uniform) |
| `work/reports/saerens_candidate_distribution.csv` | candidate vs live label counts |
| `work/reports/saerens_metrics.csv` | plausibility / collapse / recovery / adoption flags |
| `work/reports/saerens_output.txt` | run transcript |
| `work/reports/saerens_unlabelled_probs.parquet` | 25,000×19 label-free BB probs (gitignored) |
| `outputs/submission_saerens.csv` | **rejected candidate** prior-shifted submission (do not submit) |