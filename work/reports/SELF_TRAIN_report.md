# SELF-TRAIN — calibrated self-training on unlabelled + test BB (transductive, bounded)

**Task** `task_c9e7ee171e54` · **Dispatch** `ctx_e8ee12ce2a40` · **Spec** `work/specs/SELF_TRAIN_spec.md`
**Seed** `20261210` · **Labels** TRAIN-only targets/evaluation (**W-ST-1**) · **Pseudo-labels** teacher predictions on the 25k unlabelled + 15k test BB ships
**Submission** unchanged (`outputs/submission.csv` untouched; no candidate written)

Status: **succeeded** — the experiment ran end-to-end under the strict nested protocol. Calibrated
self-training **does not improve AS OOD** and is **not adopted**.

---

## 1. Headline

| question | answer |
|---|---|
| AS OOD primary (C1 primary folds, macro-F1) | no_pseudo **0.3698** · hard **0.3573** · soft **0.3592** |
| primary Δ vs no_pseudo (paired bootstrap, 1,000, seed 20261210) | hard **−0.01263** CI [−0.01792, −0.00789] p>0 = 0.000 · soft **−0.01042** CI [−0.01564, −0.00502] p>0 = 0.000 |
| region OOD | no_pseudo 0.3576 · hard **0.3627** (Δ +0.00496, CI [+0.00001, +0.01024], p = 0.976) · soft 0.3618 (Δ +0.00414, CI [−0.00041, +0.00833], p = 0.965) |
| temporal OOD | no_pseudo 0.3292 · hard 0.3279 (Δ −0.00114, CI [−0.00602, +0.00372]) · soft 0.3276 (Δ −0.00134, CI [−0.00585, +0.00325]) |
| adopted ensemble-add base / live Section 5 | **0.3791** / **0.3844** (committed references; our base recipe is the cleaned 3-member ensemble) |
| pseudo coverage | **3.6–4.4%** of the 40k pool on primary folds (mean **1,594** rows/fold); 1.5–3.2% region; 3.1–3.4% temporal |
| calibration | per-class isotonic chosen in **12/12** folds: mean ECE **0.1155 → 0.0136**, NLL **1.3468 → 1.2204** (primary; region/temporal in §5) |
| **candidate decision** | **NOT ADOPTED** — primary CI is strictly below zero and above-zero gains elsewhere are tiny and not robust; no `outputs/submission_selftrain.csv` written |
| BB accuracy | **not measured and not claimed** — BB has no labels; every number is an AS OOD proxy or a label-free diagnostic |

The protocol anchors hold exactly: the primary `teacher_base` reproduces the frozen 3-member
ensemble OOF (max |Δp| **5.00e-09**) and `no_pseudo` reproduces the committed CONFLEARN cleaned
nested OOF (max |Δp| **5.00e-09**). The comparison is therefore against known-good artifacts.

---

## 2. Rule interpretation (transductive, bounded)

The competition ships 25,000 **unlabelled** BB tracks and 15,000 **test** BB tracks with features
but no labels. Using those features unlabelled to build pseudo-labels is **transductive
self-training**, not label leakage:

- test/unlabelled **features** are used; test/unlabelled **labels** do not exist and are never
  invented, imported, or hand-assigned;
- `sample_submission.csv` is read only for the `id` column/order (never its `label` values);
- no leaderboard feedback, no external AIS data, no pretrained AIS weights, no token;
- `train_labels.csv` is read only as the supervised target and the evaluation reference for TRAIN
  (AS) ships;
- no data file is modified.

If adopted, the only new file would be `outputs/submission_selftrain.csv` (a candidate);
`outputs/submission.csv` is never overwritten.

**Scope note on the base.** The project's adopted base is the CatBoost ensemble-add
(`ensemble_add_weighted_*`, argmax OOF **0.3791**) and live Section 5 is **0.3844**. This task
uses the **cleaned 3-member ensemble** (lgb_a + lgb_b + xgb with CONFLEARN `soft_conflict`
weights, nested **0.3698**) as the teacher/student recipe, because the spec fixes the student's
real-row weights to `soft_conflict` and because that recipe is the cleaned component of the
ensemble-add. The 0.3791 / 0.3844 numbers are reported as external references. Since calibrated
self-training cannot beat the **no-pseudo** cleaned component on the primary scheme, there is no
case to re-run the heavier ensemble-add with pseudo rows.

---

## 3. Protocol (no AS validation leakage)

For each outer fold *k* of a C1 fold scheme:

1. **Teacher** = the 3-member soft-vote ensemble (exact BASE hyperparameters, class-balanced
   weights, SEED=20261210) trained on folds ≠ *k* only. Fold *k*'s labels never enter the teacher.
2. **Teacher predictions** = the 25k unlabelled + 15k test BB ships (40k pool) and fold *k* (the
   `teacher_base` reference).
3. **Calibration** = fitted on the teacher's **inner OOF** over the training pool. The pool is
   split into 2 inner groups (group-safe by outer fold when ≥3 folds remain; stratified random
   within the pool for the 2-fold temporal scheme). Inner models are trained on one group and
   predict the other, giving label-using OOF predictions **from the pool only**. Fold *k* labels
   never enter.
4. **Calibration methods**: temperature scaling (single *T*) and per-class one-vs-rest isotonic
   regression, both fitted on the inner OOF. ECE (15 bins) and NLL before/after are reported; the
   method with the lower inner NLL is applied to the teacher's pool/validation probabilities.
5. **Pseudo-selection** on calibrated teacher probabilities of the 40k pool only, with
   pre-registered per-class thresholds by TRAIN class size:
   - `identity_swap`, `rescue_assist` (and any class < 150): **p ≥ 0.99**, quota 50;
   - 150 ≤ n < 1500: **p ≥ 0.85**, quota 1,000;
   - n ≥ 1500: **p ≥ 0.80**, quota 2,000;
   - global floor p ≥ 0.60; quotas are **caps, never floors**; most-confident first (`mergesort`).
6. **Student** = the same ensemble trained on folds ≠ *k* with `soft_conflict` cleaned weights,
   plus the selected pseudo rows. Real-row weights = class-balanced × `soft_conflict` (re-derived
   on folds ≠ *k* only through `conflearn.py`'s own code path). Pseudo weights = class-balanced
   over the pseudo set, then scaled so total pseudo mass ≤ **0.5×** the real-row weight mass;
   `hard` uses the class-balanced weight, `soft` multiplies it by the calibrated confidence.
7. **Evaluation** on fold *k*'s **ORIGINAL** labels.

Variants: `teacher_base` (uncalibrated teacher argmax), `no_pseudo` (cleaned ensemble), `hard`,
`soft`. Selection is on AS OOD macro-F1; the paired bootstrap is ship-level, 1,000 resamples,
seed 20261210.

---

## 4. Calibration results (inner OOF, training pool only)

Per-class isotonic was chosen in **every fold of every scheme** (lower inner NLL than temperature
scaling). Mean values:

| scheme | ECE before | ECE temperature | ECE isotonic | NLL before | NLL temperature | NLL isotonic |
|---|---:|---:|---:|---:|---:|---:|
| primary | 0.1155 | 0.0376 | **0.0136** | 1.3468 | 1.2952 | **1.2204** |
| region | 0.1396 | 0.0447 | **0.0176** | 1.4501 | 1.3679 | **1.2659** |
| temporal | 0.1823 | 0.0522 | **0.0192** | 1.5088 | 1.3556 | **1.2566** |

Both methods sharpen the badly over-confident teacher; per-class isotonic is clearly best on NLL
and ECE, at the cost of a class-specific monotone map fitted on the pool's inner OOF. Temperature
*T* was ~1.33–1.47 on primary/region and 1.36–1.72 on temporal. Full per-fold numbers:
`work/reports/self_train_calibration.csv`.

---

## 5. Pseudo-label selection audit

Selection is driven entirely by the calibrated confidence thresholds; **the quotas never bound**
(`n_confident == n_selected` in every cell of `self_train_selection.csv`).

| scheme | selected / fold (range) | mean selected | coverage | mean confidence |
|---|---:|---:|---:|---:|
| primary | 1,452–1,763 | 1,594 | 3.6–4.4% | 0.866–0.883 |
| region | 618–1,268 | 1,044 | 1.5–3.2% | 0.880–0.906 |
| temporal | 1,226–1,364 | 1,295 | 3.1–3.4% | 0.867–0.881 |

About **60% of the selected rows are unlabelled and 40% are test** in every fold (e.g. primary
fold 0: 994 unlabelled + 562 test). The selected class distribution is dominated by
`purse_seining`, `trawling`, `gps_spoofing`, `fuel_transfer`, `going_dark`, `at_anchor` and
`sanctions_tanker`; `longlining`, `mpa_fishing`, `rendezvous_wait`, `research_survey`,
`unlicensed_fishing` and most of `tanker_transit` contributed **zero** selections.

**Rare-class protection held:** `identity_swap` and `rescue_assist` are only selectable at
p ≥ 0.99 and **got zero selections in every fold** (their threshold is asserted in the run). The
global floor p ≥ 0.60 is also asserted.

---

## 6. A/B results (AS OOD macro-F1)

### 6.1 Primary and confirm schemes

| scheme | teacher_base | **no_pseudo** | hard | soft |
|---|---:|---:|---:|---:|
| primary (screen, 5-fold C1) | 0.3379 | **0.3698** | 0.3573 | 0.3592 |
| region (confirm) | 0.3368 | 0.3576 | **0.3627** | 0.3618 |
| temporal (confirm) | 0.3183 | **0.3292** | 0.3279 | 0.3276 |
| *adopted ensemble-add reference* | *0.3791* | | | |
| *live Section 5* | *0.3844* | | | |

Top-1 values are in `work/reports/self_train_metrics.csv` (primary 0.4773 / 0.5210 / 0.5080 /
0.5096).

### 6.2 Paired bootstrap vs no_pseudo (1,000, seed 20261210)

| scheme | variant | Δ macro-F1 | 95% CI | p(Δ>0) | reading |
|---|---|---|---:|---:|---|
| primary | hard | **−0.01263** | [−0.01792, −0.00789] | 0.000 | **decisively worse** |
| primary | soft | **−0.01042** | [−0.01564, −0.00502] | 0.000 | **decisively worse** |
| region | hard | +0.00496 | [+0.00001, +0.01024] | 0.976 | barely above 0 |
| region | soft | +0.00414 | [−0.00041, +0.00833] | 0.965 | spans 0 |
| temporal | hard | −0.00114 | [−0.00602, +0.00372] | 0.335 | neutral |
| temporal | soft | −0.00134 | [−0.00585, +0.00325] | 0.268 | neutral |

Against the uncalibrated `teacher_base` both pseudo variants and `no_pseudo` are strongly
positive (Δ ≈ +0.020 primary, +0.025 region, +0.010 temporal), i.e. the cleaned weights help as
already established by CONFLEARN; **adding pseudo rows on top of cleaning is what hurts**.

### 6.3 Per-fold stability (primary)

| fold | no_pseudo | hard | soft |
|---|---:|---:|---:|
| 0 | 0.3672 | 0.3670 | 0.3760 |
| 1 | 0.3832 | 0.3810 | 0.3880 |
| 2 | 0.3783 | 0.3781 | **0.3206** |
| 3 | 0.3609 | 0.3588 | 0.3547 |
| 4 | 0.3554 | **0.3228** | 0.3567 |

Hard collapses on fold 4 and soft collapses on fold 2; the pooled loss is not a single outlier
but the per-fold view shows the instability of adding the pseudo set. Region is mildly positive
in 4/5 folds (e.g. 0.3530→0.3622, 0.3402→0.3455), temporal is mixed.

### 6.4 Per-class F1 deltas (primary, vs no_pseudo)

`hard` is lower on **17/18** classes (only `drifting_breakdown` is +0.0002) and `soft` on
**15/18**. Largest soft losses: `identity_swap −0.0361`, `unlicensed_fishing −0.0185`,
`going_dark −0.0161`, `catch_transshipment −0.0157`, `gps_spoofing −0.0153`; soft gains on
`rendezvous_wait +0.0143`, `drifting_breakdown +0.0037`, `sanctions_tanker +0.0021`. Full table:
`work/reports/self_train_per_class.csv`.

`identity_swap` and `rescue_assist` got **zero pseudo rows**, so their changes come only from the
student's re-weighting — further evidence that the pseudo mass distorts the class balance that
CONFLEARN's cleaned weights were tuned to produce.

---

## 7. Target-domain diagnostics (label-free; no BB accuracy claim)

| scheme | variant | selected/fold | coverage | mean conf | teacher–student agreement (pool) | test argmax changed | test mean KL |
|---|---|---:|---:|---:|---:|---:|---:|
| primary | no_pseudo | 1,594 | 3.98% | 0.876 | 0.657 | 23.8% | 0.190 |
| primary | hard | 1,594 | 3.98% | 0.876 | 0.660 | 27.3% | 0.321 |
| primary | soft | 1,594 | 3.98% | 0.876 | 0.670 | 27.3% | 0.313 |
| region | hard | 1,044 | 2.61% | 0.893 | 0.679 | 23.9% | 0.237 |
| temporal | hard | 1,295 | 3.24% | 0.874 | 0.703 | 21.0% | 0.231 |

- **Coverage** is thin (1.5–4.4%): the calibrated teacher is confident on only a small, AS-like
  slice of the BB pool.
- **Confidence** of selected rows is high (mean ≈ 0.87–0.91), as intended by the thresholds.
- **Teacher–student agreement** on the *selected* rows is 1.000 by construction (those rows are
  in the student's training set); it is not evidence of generalisation and is not used as one.
- **Test shift**: pseudo training changes the test argmax on ~27% of test ships (primary hard)
  versus ~24% for the no-pseudo student, with a higher mean KL (0.32 vs 0.19). The student moves
  test predictions materially, not cosmetically.
- **BB accuracy is never measured and never claimed.** BB ships have no labels; no external labels
  were used and no hand-labelling was done.

---

## 8. Decision and recommendation

**Calibrated self-training is NOT ADOPTED.**

1. On the primary AS OOD scheme both pseudo variants are **decisively worse** than the no-pseudo
   cleaned ensemble (hard −0.0126, soft −0.0104, CIs strictly below zero). The adoption rule
   requires a CI excluding zero in the positive direction; it fails.
2. Region is the only place with a positive point estimate (hard +0.0050, CI lower bound +0.00001;
   soft CI spans 0). That is not enough to offset a clear primary loss and does not reproduce on
   temporal.
3. Both variants remain far below the adopted ensemble-add base **0.3791** and live Section 5
   **0.3844**; pseudo-labelling the cleaned component cannot close that gap.
4. Mechanism: the calibrated teacher confidently labels only the classes it already handles on AS
   (`purse_seining`, `trawling`, `gps_spoofing`, ...), while the hard classes where adaptation
   would matter (`longlining`, `rendezvous_wait`, `research_survey`, `mpa_fishing`) contribute
   nothing. The added 1.5–4.4% pseudo mass shifts the student toward already-known classes and
   perturbs the cleaned class balance.

**Recommendation: do not ship a self-training submission.** Keep the adopted ensemble-add base
(0.3791) and live Section 5 (0.3844) unchanged. No `outputs/submission_selftrain.csv` was written;
`outputs/submission.csv` is untouched. If this is revisited, the binding constraint is calibrated
teacher confidence on the *hard* classes — not the size of the unlabelled/test pool.

---

## 9. Determinism

- All fits use SEED=20261210 with deterministic LightGBM settings (`deterministic=True`,
  `force_row_wise=True`), fixed member order, `mergesort` tie-breaking, and a fixed bootstrap seed.
- The selection thresholds/quotas and the weighting rules are pre-registered constants in
  `work/scripts/self_train.py`.
- **Determinism status:** one full run was executed (~42.5 min). A second full run was **not**
  executed (the task owner said it is not needed). Determinism is argued from the fixed seeds,
  fixed fold/member order, deterministic LightGBM settings, `mergesort` tie-breaking, and the
  pre-registered thresholds/quotas; it is not demonstrated by a second run in this task.

---

## 10. Artifacts

| path | content | rows | tracking |
|---|---|---:|---|
| `work/scripts/self_train.py` | the pipeline | — | **tracked** |
| `work/reports/self_train_metrics.csv` | scheme × variant macro-F1 / top-1 | 12 | **tracked** |
| `work/reports/self_train_per_class.csv` | per-class P/R/F1 by scheme/variant | 216 | **tracked** |
| `work/reports/self_train_fold_metrics.csv` | per-fold macro-F1 / top-1 | 60 | **tracked** |
| `work/reports/self_train_bootstrap.csv` | paired bootstrap Δs | 12 | **tracked** |
| `work/reports/self_train_calibration.csv` | ECE/NLL before/after per fold | 12 | **tracked** |
| `work/reports/self_train_selection.csv` | per-fold per-class selection audit | 216 | **tracked** |
| `work/reports/self_train_diagnostics.csv` | coverage / confidence / agreement / test shift | 36 | **tracked** |
| `work/reports/self_train_manifest.csv` | artifact md5 manifest | 6 | **tracked** |
| `work/reports/self_train_output.txt` | deterministic run log | — | **tracked** |
| `work/specs/SELF_TRAIN_spec.md` | task spec (copy of record) | — | **tracked** |

No parquet or data artifact is written because the experiment was not adopted. No data file was
modified. `outputs/submission.csv` and `outputs/submission_selftrain.csv` do not exist from this
task.

### md5 (tracked artifacts)

```
933e4993b8609d95f9c3402494a1c1cb  self_train_bootstrap.csv
1898742e4bc2051c2bee4f2d202da21f  self_train_calibration.csv
0041d3d7397cd315b9bf67748354ee20  self_train_diagnostics.csv
7d71a762846c5bd70c110b08afe2cd1c  self_train_fold_metrics.csv
aba0721d0c9979da7d20e04d0b7abded  self_train_manifest.csv
f257dc8ee075861d22fbc80384017bfc  self_train_metrics.csv
00e97741a4e535e6aae0228f0b74e5e8  self_train_per_class.csv
1cea6d9476034e6cd2e5bb0920d212dc  self_train_selection.csv
```

---

## 11. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of temporal joins | **inherited** | consumes committed FE1/base features, C1 folds, and the CONFLEARN weights; no new side-table join |
| **E2** nested cross-fitting | **respected, centrally** | per outer fold *k*: teacher trained on folds ≠ *k* only; calibration fitted on inner OOF over the pool only; pseudo-selection uses pool predictions only; student evaluated on fold *k*'s ORIGINAL labels. Anchors reproduce the frozen ensemble (5.00e-09) and CONFLEARN cleaned OOF (5.00e-09) |
| **E3** pair-label discipline | **n/a / respected** | no partner labels anywhere; C1 fold grouping untouched; selection operates on ship-level probabilities |
| **E4** reproducibility | **honoured** | seeded, deterministic members, fixed fold order and `mergesort`; script + report + small metrics committed; single run (second run not required) |
| **E5** Kaggle privacy | **n/a / honoured** | no token, no upload, no external AIS data |
| **E6/E7** sentinels / duplicates | **inherited** | no new ping-level computation |
| **E8** weights / thresholds | **respected** | class-balanced training weights preserved; pseudo mass capped at 0.5× the real-row mass; no class-prior weighting; no label smoothing; rare classes only at p ≥ 0.99 and got zero selections |
| **E9** sample_submission / LB | **honoured** | `sample_submission.csv` read only for ids/order in the (not-adopted) candidate path; no leaderboard; submission unchanged |
| **E10** audit | **this table** | label reads are exactly the TRAIN-only target/evaluation authorised by W-ST-1; pseudo-labels are model predictions, never labels; test is used unlabelled |

**W-ST-1 (standing waiver):** `train_labels.csv` is read only as the supervised target and the
evaluation reference for **TRAIN (AS)** ships. Pseudo-labels are **teacher predictions on the
25,000 unlabelled + 15,000 test BB ships** — never derived from test labels, `sample_submission`
label values, leaderboard feedback, external AIS data, or hand-labelling. The nested teacher
protocol guarantees a pseudo-label used to train fold *k*'s student cannot encode fold *k*'s
labels. The test ships are used **unlabelled** (transductive), which is the documented rule
interpretation. No BB accuracy is claimed.
