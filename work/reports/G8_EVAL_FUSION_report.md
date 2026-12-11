# G8-EVAL-FUSION — Group 8 OOD value and a small CORAL/DANN tabular fusion

**Task** `task_9adbe569da35` · **Dispatch** `ctx_4fee56c1dd3d` · **Spec** `work/specs/G8_EVAL_FUSION_spec.md`
**Seed** `20261210` everywhere · **Folds** C1 `primary` / `region` / `temporal` consumed verbatim.
**Scripts** `work/scripts/g8_eval.py` (Stage 1) · `work/scripts/g8_fusion.py` (Stage 2)
**Raw logs** `work/reports/g8_eval_output.txt` · `work/reports/g8_fusion_output.txt`

Status: **succeeded**. Recommendation: **drop Group 8 and keep LGBM-A** (FE1-only). Neither the
relativised Group 8 block nor CORAL/DANN clears the decision rule, so Section 5 should proceed on
LGBM-A. No submission change was made.

---

## 1. Stage 1 headline — Group 8 on top of LGBM-A

| fold set | variant | features | OOF macro-F1 | Δ vs A | OOF top-1 |
|---|---|---|---|---|---|
| **primary** (5-fold SGKF) | A FE1-only | 108 | **0.3294** | — | 0.4659 |
| | B FE1 + G8 | 143 | 0.3241 | **−0.0053** | 0.4666 |
| **region** (leave-one-region-out, k=5) | A FE1-only | 108 | **0.3235** | — | 0.4658 |
| | B FE1 + G8 | 143 | 0.3233 | **−0.0002** | 0.4695 |
| **temporal** (2-fold holdout) | A FE1-only | 108 | **0.3123** | — | 0.4781 |
| | B FE1 + G8 | 143 | 0.3111 | **−0.0012** | 0.4808 |

* Reference A reproduces the committed LGBM-A **exactly** on the primary folds: **0.3294**
  macro-F1 / 0.4659 top-1 (`g8_oof_primary_a.parquet` md5 `11fd47bc…` is the same file hash the
  G6 ablation recorded for its FE1-only variant). Same folds, hyperparameters, seed, weights.
* Variant B adds **all 35 Group 8 columns through `relativise_group8()` only**: the 24 embeddings
  and 3 reconstruction errors as `RELATIVISE_ALL`, the 7 `ptype_*` + `type_discrepancy` as
  `AUXILIARY` (clipped to [0,1] then per-sea/per-fold rank). No raw embedding enters the matrix;
  `split`/`domain` are never inputs.
* The block is **neutral-to-negative on every OOD split**. It loses the most where it would need
  to help: the primary ship-grouped CV (−0.0053).

### Paired ship-level bootstrap (1,000 resamples, SEED=20261210)

| fold set | comparison | Δ mean | 95 % CI | P(Δ ≤ 0) |
|---|---|---|---|---|
| primary | B − A | −0.0054 | [−0.0127, +0.0018] | 0.920 |
| region | B − A | −0.0002 | [−0.0083, +0.0080] | 0.514 |
| temporal | B − A | −0.0013 | [−0.0083, +0.0053] | 0.633 |

No interval excludes 0; the primary delta is centred below zero. The first half of the ship rule
("OOD macro-F1 improves with a CI excluding 0") fails.

### Per-class F1 delta (B − A), all 18 classes

| class | primary | region | temporal |
|---|---|---|---|
| at_anchor | +0.0079 | +0.0013 | +0.0102 |
| cargo_transit | −0.0050 | −0.0006 | +0.0016 |
| catch_transshipment | +0.0011 | +0.0189 | +0.0006 |
| drifting_breakdown | +0.0168 | −0.0065 | −0.0053 |
| fuel_transfer | +0.0114 | −0.0076 | +0.0166 |
| going_dark | +0.0101 | +0.0214 | +0.0083 |
| gps_spoofing | −0.0299 | −0.0131 | −0.0113 |
| identity_swap | −0.0247 | −0.0491 | 0.0000 |
| longlining | −0.0112 | +0.0024 | +0.0173 |
| mpa_fishing | −0.0163 | −0.0117 | +0.0047 |
| purse_seining | +0.0005 | +0.0049 | +0.0081 |
| rendezvous_wait | −0.0382 | +0.0197 | −0.0302 |
| rescue_assist | −0.0114 | +0.0049 | −0.0507 |
| research_survey | −0.0126 | +0.0176 | −0.0153 |
| sanctions_tanker | +0.0074 | +0.0108 | +0.0183 |
| tanker_transit | +0.0062 | −0.0032 | −0.0084 |
| trawling | +0.0002 | +0.0016 | −0.0015 |
| unlicensed_fishing | −0.0077 | −0.0155 | +0.0148 |

The second half of the rule ("targeted rare classes improve without broad degradation") also
fails. There are local gains (e.g. `going_dark` +0.010/+0.021/+0.008, `catch_transshipment`
+0.019 on region), but they are offset by broad losses on the behavioural classes that carry the
signal: `gps_spoofing` falls on all three splits, `identity_swap` falls on two, and
`rendezvous_wait`/`rescue_assist` are mixed with a −0.051 temporal `rescue_assist` loss. This is
the same pattern the G6 ablation found for the encounter block: small, non-significant gains in
some rare classes paid for by losses in others.

**Stage 1 verdict: DROP Group 8.** It is not shipped as a main-model feature and no per-class
rescue is attempted (the required positive CI is absent).

---

## 2. Stage 1 design (what was actually run)

* **Feature matrix A** is the exact `baseline_model.py` LGBM-A path: `fe1_base.parquet` 53 KEEP
  plus 55 RELATIVISE columns rebuilt **inside every outer fold** by
  `fe1_featurize.fold_relativise()` (AS reference = that fold's training ships; BB reference =
  the label-free unlabelled+test pool). 108 columns.
* **Feature matrix B** = A + 35 `_g8rel` columns from `group8_transform.relativise_group8()`
  fitted with the same outer split: an AS ship's value is relativised against the AS ships of
  the *other* folds only (a row's own fold never contributes); BB rows use the whole label-free
  BB pool. 143 columns. Feature counts are asserted at run time.
* **Model / weights:** `fit_lgb` from `baseline_model.py` — `num_leaves=15, lr=0.10,
  colsample_bytree=0.8, subsample=0.9, min_child_samples=20, max_bin=255, n_estimators=200,
  deterministic=True, force_row_wise=True, num_threads=4`; class-balanced sample weights fitted
  on the training fold (E8); argmax, no threshold tuning, no class priors.
* **OOD protocol:** the three C1 fold files are consumed verbatim — `primary`
  (`StratifiedGroupKFold` with encounter components), `region` (leave-one-region-out k=5) and
  `temporal` (train / 2026-08-10..2026-08-30 holdout, 19,527 / 5,473). No random CV is used.
* **Label discipline:** `train_labels.csv` is read only as the supervised target and the
  evaluation reference for the 25,000 TRAIN ships. The Group 8 block and both relativisation
  transforms are label-free; no label-derived feature, prior or threshold is produced. Pair
  labels do not exist here; encounter components stay in one fold via C1 (E3).

---

## 3. Stage 2 headline — small MLP, no-adapt vs CORAL vs DANN

Architecture (CPU, deterministic, `torch.set_num_threads(1)`): categorical embeddings for
`vessel_type_code` / `flag_code`, numeric trunk `Linear(135→64) → ReLU → Dropout(0.2) →
Linear(64→32) → ReLU`, classifier `Linear(32→18)`; domain head `Linear(32→2)` behind a
gradient-reversal layer. Inputs: the same 108 FE1 columns + the 27 relativised Group 8 primary
columns (24 embeddings + 3 recon errors; the auxiliary `ptype`/`discrepancy` columns were left
out of the fusion input to keep it to the primary contract). 135 features.

Training: class-balanced cross-entropy, Adam (`lr=1e-3`, `weight_decay=1e-4`), batch 512, at
most 60 epochs, early stopping on the AS validation fold's macro-F1 (patience 10). CORAL adds
`‖C_s − C_t‖²_F / (4d²)` on the penultimate layer (`coral_weight=1.0`); DANN adds a 2-class
domain classifier with the standard `λ = 0.5·(2/(1+e^{−10p}) − 1)` ramp. The BB pool
(unlabelled + test, 40,000 ships) supplies **features only** as the unlabelled target.

| fold set | model | AS OOF macro-F1 | Δ vs LGBM-A | OOF top-1 | best epoch (mean) |
|---|---|---|---|---|---|
| **primary** | LGBM-A (Stage 1) | **0.3294** | — | 0.4659 | — |
| | MLP no-adapt | 0.2793 | **−0.0500** [−0.0600, −0.0401] | 0.3577 | 9.4 |
| | MLP + CORAL | 0.2743 | **−0.0549** [−0.0649, −0.0454] | 0.3551 | 8.8 |
| | MLP + DANN | 0.2773 | **−0.0519** [−0.0616, −0.0423] | 0.3611 | 8.6 |
| **region** | LGBM-A (Stage 1) | **0.3235** | — | 0.4658 | — |
| | MLP no-adapt | 0.2760 | **−0.0475** [−0.0578, −0.0384] | 0.3644 | 9.8 |
| | MLP + CORAL | 0.2737 | **−0.0498** [−0.0604, −0.0404] | 0.3534 | 14.6 |
| | MLP + DANN | 0.2742 | **−0.0493** [−0.0599, −0.0402] | 0.3543 | 14.8 |

Brackets are paired ship-level bootstrap 95 % CIs (1,000 resamples, SEED=20261210). All six
intervals lie wholly below zero.

### Domain diagnostic (label-free; linear probe on the penultimate layer)

| fold set | variant | domain AUC (AS vs BB) | BB confidence (mean max prob) | BB entropy (mean) |
|---|---|---|---|---|
| primary | MLP no-adapt | 0.6964 | 0.3520 | 1.7215 |
| primary | MLP + CORAL | 0.6811 | 0.3501 | 1.7295 |
| primary | MLP + DANN | 0.7223 | 0.3508 | 1.7235 |
| region | MLP no-adapt | 0.8237 | 0.3574 | 1.6901 |
| region | MLP + CORAL | 0.8341 | 0.3815 | 1.6118 |
| region | MLP + DANN | 0.8260 | 0.3840 | 1.6039 |

The AUC is a 3-fold stratified logistic-regression probe (balanced 5,000 AS vs 5,000 BB sample,
SEED=20261210) over the learned features — a diagnostic, never a model input. CORAL lowers the
primary-domain AUC slightly (0.696 → 0.681); DANN does not lower it (0.722), so the adversarial
head did not produce measurable second-order alignment at this scale. Target confidence/entropy
move by <0.03 nats across variants; the adaptation terms do not meaningfully sharpen or smooth
the BB predictions.

### Per-class behaviour (fusion − LGBM-A F1, primary)

The MLP loses mostly on `at_anchor` (−0.368), `longlining` (−0.205), `tanker_transit` (−0.174)
and `gps_spoofing` (−0.118), and gains on `rendezvous_wait` (+0.138), `rescue_assist` (+0.130),
`purse_seining` (+0.038) and `trawling` (+0.032). CORAL/DANN shift the same classes by similarly
small amounts. There is no configuration where rare classes improve without broad regression, so
the fusion rule ("beats LGBM-A on AS OOD macro-F1 without rare-class regression") is not met.

### Compute

Stage 2 ran 2 fold sets × (5 + 5) folds × 3 variants in **321.7 s wall** on the repo CPU
(torch threads = 1), plus ~1 min of feature assembly. Stage 1 (both variants × 12 folds) is the
expensive part: ~18 min per full run.

### Documented flags

```
uv run work/scripts/g8_fusion.py --fold-sets primary,region [--max-epochs N]
```

`--max-epochs` exists only for smoke runs; the reported results use the default 60 (best epochs
above). The reported configuration is exactly the module-level `CFG` printed in the log.

---

## 4. Honest recommendation

**Keep LGBM-A (FE1-only) and move to Section 5.** Stage 1 removes Group 8 (no OOD gain, primary
delta negative, no CI excluding 0, rare-class losses). Stage 2 does not rescue it: even the best
adapted MLP is ~0.05 macro-F1 below LGBM-A on both primary and leave-one-region-out, and the
CIs exclude zero. The label-free BB target does not buy back the capacity gap at this network
size, and CORAL/DANN move the domain AUC by at most ~0.015 in the wrong direction.

A caveat that cuts *for* LGBM-A, not against the honest conclusion: the MLP was deliberately
small, untuned and early-stopped (best epoch ≈ 9), so this is a test of the adaptation mechanism
at fixed small capacity, not an exhaustive neural tabular baseline. Tuning the MLP could narrow
the gap, but the spec's rule is against the LGBM-A reference as it stands, and neither adaptation
term helped relative to the no-adapt MLP on the primary folds, so there is no evidence that
further MLP work would favour fusion. Section 5 (per-class thresholds, binary detectors for the
rare classes, the anchor/wait/breakdown boundary) remains the productive path.

---

## 5. Determinism

* **Stage 1 — two full runs, byte-identical.** `uv run work/scripts/g8_eval.py` was run twice;
  `md5sum -c` confirms identical MD5s for all six OOF parquets (`primary/region/temporal × A/B`),
  `g8_eval_metrics.csv`, `g8_eval_per_class.csv`, `g8_eval_fold_metrics.csv`,
  `g8_eval_bootstrap.csv`, `g8_confusion_all.csv` and `g8_eval_output.txt`. LGBM is pinned
  `deterministic=True, force_row_wise=True, num_threads=4`; there is no wall-clock string in any
  tracked output.
* **Stage 2 — seed-deterministic, re-run verified.** `torch.use_deterministic_algorithms(True)`,
  `torch.set_num_threads(1)`, `torch.manual_seed(20261210 (+1000·fold))`, seeded sampling
  generators, fixed `CFG`. Two runs with the reported flags produced identical MD5s for
  `g8_fusion_metrics.csv`, `g8_fusion_per_class.csv`, `g8_fusion_fold_metrics.csv`,
  `g8_fusion_domain.csv` and `g8_fusion_bootstrap.csv`; only the `compute: … s wall` line in the
  log differs by construction.

---

## 6. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1 as-of** | **PASS (inherited, no new join)** | This task adds no side-table join. It consumes FE1 + the pre-built Group 8 block; no `port_calls`, `licences`, `registry_history` or destination is read here, so there is nothing post-track to date-filter. |
| **E2 nested cross-fitting** | **PASS** | Outer folds are the three C1 files verbatim. Inside every outer fold the FE1 RELATIVISE quantiles and the Group 8 per-sea quantiles are refit from that fold's AS training ships (BB from the label-free pool), and class-balanced weights come from the training fold only. Fusion preprocessing (median, mean/std, category vocabulary) is fitted on the training fold; the vocabulary is a label-free union of AS+BB values. No validation row contributes to its own prediction; no hyperparameter or threshold is tuned; argmax only. |
| **E3 pair-label discipline** | **PASS** | No pair label is read. `domain`/`split` are used only as label-free keys to fit relativisation and to define the BB pool, never as model inputs (asserted). Encounter components stay in one fold via the C1 primary files; the grouping is the committed C1 grouping. |
| **E4 reproducibility** | **PASS** | `uv run` on the repo-local `.venv`, SEED=20261210, Stage 1 two-run byte-identical, Stage 2 seed-deterministic; the stray `-l` file was removed in this task; code + report + small metrics committed. |
| **E5 Kaggle privacy** | **PASS (not exercised)** | No Kaggle upload, no external AIS data, no AIS-pretrained weights (torch/sklearn/lightgbm are generic), no token. |
| **E6 sentinels** | **PASS (inherited)** | `heading=511`, `rot=−128`, `nav_status=15` are masked upstream in FE1/the Group 8 block before kinematics; this task consumes the masked features. |
| **E7 duplicates** | **PASS (inherited)** | FE1/ping aggregation already collapses exact `(ship_id, ts)` duplicates; this task adds no ping-rate or coverage statistic. |
| **E8 weights/thresholds** | **PASS** | Class-balanced weights from the training fold for LightGBM and for the MLP CE; no empirical-prior weighting, no label smoothing, no per-class thresholds/multipliers; argmax. |
| **E9 submission/leaderboard** | **PASS** | `sample_submission.csv` and the leaderboard are never read; no test ship is labelled or hand-labelled; `outputs/submission.csv` untouched (no submission change). |
| **E10 audit** | **PASS** | This table; labels TRAIN-only; all features label-free. The OOF probability parquets are the only label-bearing artifacts and are diagnostic/regenerable. Re-running Stage 1 for the byte-identical determinism check is the E10-W4-permitted case and is disclosed in §5. |

No new waiver is required. The existing W-ABL-1 TRAIN-only diagnostic label-use waiver covers the
OOF evaluation artifacts; this task adds no new label-derived feature.

---

## 7. Label-free / transductive caveat (Stage 2)

The BB pool (unlabelled + test, 40,000 ships) was used **only through its features**: no BB or
test label exists in the code path, no pseudo-label is produced, no test ship is hand-labelled,
and `sample_submission` is never opened. This is a legitimate transductive/domain-adaptation
setup, but it means the Stage 2 numbers are **not** an inductive guarantee for unseen ships; the
model's corpus statistics were fitted on the same sea it was evaluated against. Because fusion
did not win anyway, nothing downstream depends on this caveat.

Group 8 itself is transductive by construction (a seeded 5-fold adversarial AS-vs-BB AUC of
0.9619 on the raw block; `GROUP8_report.md`), which is exactly why only the relativised contract
was tested and why the residual regional separability (0.8237–0.8341 domain AUC in the region
folds) is reported rather than hidden.

---

## 8. Artefacts

| path | content | tracking |
|---|---|---|
| `work/scripts/g8_eval.py` | Stage 1 A/B ablation over primary/region/temporal, bootstrap, self-checks | tracked |
| `work/scripts/g8_fusion.py` | Stage 2 no-adapt / CORAL / DANN MLP, domain AUC, confidence/entropy | tracked |
| `work/reports/g8_eval_output.txt` | Stage 1 verbatim log, all self-checks PASS | tracked |
| `work/reports/g8_fusion_output.txt` | Stage 2 verbatim log, all self-checks PASS | tracked |
| `work/reports/g8_eval_metrics.csv` · `g8_eval_per_class.csv` · `g8_eval_fold_metrics.csv` · `g8_eval_bootstrap.csv` · `g8_confusion_all.csv` | Stage 1 metrics (TRAIN-only evaluation) | tracked |
| `work/reports/g8_fusion_metrics.csv` · `g8_fusion_per_class.csv` · `g8_fusion_fold_metrics.csv` · `g8_fusion_domain.csv` · `g8_fusion_bootstrap.csv` | Stage 2 metrics | tracked |
| `work/reports/g8_oof_{primary,region,temporal}_{a,b}.parquet` | 25,000 × 22 OOF probabilities each; regenerable | gitignored (large) |

### Limitations

* The MLP is small and untuned by design (bounded experiment); its absolute score is not a
  competitive tabular baseline, only a controlled test of the adaptation terms.
* CORAL/DANN were run at one fixed weight (`coral_weight=1.0`, `dann_max=0.5`) and one ramp; no
  sensitivity sweep was performed within the time box.
* Stage 2 covers `primary` and `region`; the `temporal` fold set was evaluated in Stage 1 only.
  Fusion had already lost decisively on two OOD splits, so extending it would not change the
  recommendation.
* The domain AUC is a linear probe on penultimate features; a non-linear probe could rank the
  variants differently, but the macro-F1 gap is an order of magnitude larger than these
  diagnostic differences.
