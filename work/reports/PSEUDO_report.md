# PSEUDO — pseudo-labelling the 25k unlabelled BB tracks, tested on AS OOD

**Task** `task_6d70a4dcd4fc` · **Spec** `work/specs/PSEUDO_spec.md` · **Finalize** `work/specs/PSEUDO_FINALIZE_spec.md`
**Seed** `20261210` · **Labels** TRAIN-only targets/evaluation (**W-PSEUDO-1**) · **Pseudo-labels** teacher predictions on the 25k unlabelled BB ships only
**Submission** unchanged · **Test set** never pseudo-labelled

Status: **succeeded** — pseudo-labelling is rejected on the evidence. It degrades the primary AS OOD
metric and is neutral on the region/temporal schemes; the honest recommendation is **skip it**.

This report is written from the completed run's log (`work/reports/pseudo_output.txt`) and its
artifacts. The training was **not** re-run for this finalize task (spec step 1).

---

## 1. Headline

| question | answer |
|---|---|
| nested primary (C1 primary folds, 5-fold, AS OOD macro-F1) | no_pseudo **0.3698** (top-1 0.5210) · hard **0.3547** (0.5068) · soft **0.3504** (0.4982) |
| hard vs no_pseudo | Δ **−0.01516**, CI [−0.02090, −0.00938], p(Δ>0) = 0.000 — **decisively worse** |
| soft vs no_pseudo | Δ **−0.01938**, CI [−0.02524, −0.01330], p(Δ>0) = 0.000 — **decisively worse** |
| region OOD | no_pseudo 0.3576 · hard 0.3583 · Δ **+0.00074**, CI [−0.00384, +0.00534] — **spans 0, neutral** |
| temporal OOD | no_pseudo 0.3292 · hard 0.3319 · Δ **+0.00273**, CI [−0.00212, +0.00812] — **spans 0, neutral** |
| pseudo selection (full-train final table) | **2,425** of 25,000 BB ships selected (9.7%) across **12 classes**; quotas never binding; rare classes identity_swap / rescue_assist: **0 selected** |
| **chosen variant** | **no_pseudo** (0.3698 — no pseudo student was trained) |
| BB accuracy | **not measured and not claimed** — BB has no labels; only the AS OOD proxy and label-free diagnostics exist |
| recommendation | **SKIP pseudo-labelling for Section 5.** No AS OOD gain anywhere; a real loss on the primary scheme. The cleaned ensemble (CONFLEARN `soft_conflict`) remains the Section 5 base |

The no-pseudo student reproduces the committed CONFLEARN cleaned OOF exactly
(max |Δp| = **5.00e-09**, the parquets' 8-decimal rounding), so the comparison is anchored to a
known-good reference rather than to a re-implementation.

---

## 2. Method (nested teacher/student over the cleaned ensemble)

Base recipe = CONFLEARN `ec5e550`: the 3-member soft-vote ensemble (lgb_a + lgb_b + xgb, exact
BASE hyperparameters, SEED=20261210) with the `soft_conflict` cleaned per-row weights. Fold-wise
cleaning plans are re-derived here through the same `conflearn.py` code path, fitted on the
training folds only.

For each outer fold k of a fold scheme:

1. **Teacher** = the 3-member ensemble trained on folds ≠ k only (cleaned weights) → predicts the
   25,000 unlabelled BB ships. Fold k's labels never enter the teacher, so a pseudo-label used to
   train fold k's student cannot encode fold k's target (**E2**).
2. **Selection** on teacher probabilities, pre-registered by train class size (below).
3. **Student** = the same ensemble trained on the AS training folds **plus** the selected
   pseudo-BB rows (class-balanced weights, total pseudo mass capped at 0.5× the AS weight total),
   evaluated on held-out fold k against **original** labels.
4. **Variants**: `no_pseudo` (student = the cleaned ensemble; the reference), `hard`
   (class-balanced pseudo weight), `soft` (pseudo weight further scaled by teacher max prob).

**Pre-registered selection rules** (`select_pseudo` in `work/scripts/pseudo_label.py`):

| train class size | threshold | quota (cap, never a floor) |
|---|---|---|
| n ≥ 1500 | p ≥ 0.90 | 2,000 |
| 150 ≤ n < 1500 | p ≥ 0.95 | 1,000 |
| identity_swap (78), rescue_assist (97) | p ≥ 0.99 | 100 |

Class-balanced weights over the pseudo set, then a global scale so total pseudo mass ≤
`PSEUDO_MASS_CAP = 0.5` × AS training weight mass. The cap was never binding on the primary
folds (s = 1.000 everywhere) and only mildly on temporal fold 0 (s = 0.923).

Evaluation: AS OOD macro-F1 on the C1 primary folds (screen) and region + temporal (confirm),
paired ship-level bootstrap (1,000, seed 20261210) vs the no-pseudo student. No public-leaderboard
tuning; the clean-subset metric is diagnostic only and is not used here for selection.

---

## 3. Pseudo-label selection audit

On the **full-train** teacher (all 25,000 AS ships, cleaned weights), predicting the 25,000
unlabelled BB ships (`work/reports/pseudo_distribution.csv`, reproduced in the log §5):

| class | n_train | threshold | quota | n_confident | n_selected | mean conf |
|---|---:|---:|---:|---:|---:|---:|
| at_anchor | 2837 | 0.90 | 2000 | 231 | 231 | 0.9314 |
| cargo_transit | 4441 | 0.90 | 2000 | 26 | 26 | 0.9187 |
| catch_transshipment | 595 | 0.95 | 1000 | 79 | 79 | 0.9810 |
| drifting_breakdown | 757 | 0.95 | 1000 | 157 | 157 | 0.9709 |
| fuel_transfer | 634 | 0.95 | 1000 | 102 | 102 | 0.9869 |
| going_dark | 579 | 0.95 | 1000 | 154 | 154 | 0.9855 |
| gps_spoofing | 459 | 0.95 | 1000 | 140 | 140 | 0.9938 |
| identity_swap | 78 | 0.99 | 100 | 0 | 0 | — |
| longlining | 2086 | 0.90 | 2000 | 0 | 0 | — |
| mpa_fishing | 542 | 0.95 | 1000 | 0 | 0 | — |
| purse_seining | 1723 | 0.90 | 2000 | 740 | 740 | 0.9774 |
| rendezvous_wait | 1009 | 0.95 | 1000 | 0 | 0 | — |
| rescue_assist | 97 | 0.99 | 100 | 0 | 0 | — |
| research_survey | 1090 | 0.95 | 1000 | 0 | 0 | — |
| sanctions_tanker | 438 | 0.95 | 1000 | 81 | 81 | 0.9864 |
| tanker_transit | 3461 | 0.90 | 2000 | 107 | 107 | 0.9199 |
| trawling | 3466 | 0.90 | 2000 | 606 | 606 | 0.9366 |
| unlicensed_fishing | 708 | 0.95 | 1000 | 2 | 2 | 0.9660 |
| **total** | 25,000 | | | | **2,425** | |

Observations, stated plainly:

- **2,425 / 25,000 = 9.7% coverage**, across **12 classes**. (The task brief said "8 classes";
  the artifact says 12. Verified by direct count on `pseudo_labels_final.csv` — the 12 non-zero
  rows above sum to exactly 2,425. The brief's count is a counting slip, not a data discrepancy.)
- **`n_confident == n_selected` for every class**, so no quota ever bound — selection is driven
  entirely by the confidence thresholds.
- **identity_swap and rescue_assist contributed zero selections**, so the p ≥ 0.99 rare-class rule
  holds trivially. Verified on the table: no selected row has either label.
- Minimum selected confidence is **0.9001** (>= the 0.90 floor) and no selected row falls below
  its own class threshold; both are `[PASS]` lines in the log.
- The distribution is dominated by purse_seining (740), trawling (606), at_anchor (231) — the
  classes the teacher already predicts confidently on AS. **longlining, rendezvous_wait,
  research_survey, mpa_fishing contributed nothing at all**: the very classes where extra data
  would most plausibly help are the ones the teacher cannot confidently label, which is the
  central reason this experiment had little room to succeed.
- Per-fold students used 2,480–2,710 selected BB rows on the primary folds (9.9–10.8%), 2,026–3,205
  on region (8.1–12.8%) and 3,148 / 2,941 on temporal — consistent with the full-train 2,425.

---

## 4. Results

### 4.1 Nested primary (screen, 5-fold C1 primary, AS OOD macro-F1)

| variant | OOF macro-F1 | top-1 | Δ vs no_pseudo (paired bootstrap, 1,000, seed 20261210) |
|---|---:|---:|---|
| **no_pseudo (chosen)** | **0.3698** | 0.5210 | — |
| hard | 0.3547 | 0.5068 | **−0.01516** CI [−0.02090, −0.00938], p(Δ>0) = 0.000 |
| soft | 0.3504 | 0.4982 | **−0.01938** CI [−0.02524, −0.01330], p(Δ>0) = 0.000 |

Both pseudo variants lose, with CIs entirely below zero. **The chosen primary variant is
`no_pseudo`.** Because `no_pseudo` won on the screen, `hard` (the better pseudo variant) was
carried into the OOD confirm schemes as the mandated comparison.

### 4.2 Region and temporal OOD (confirm)

| scheme | no_pseudo | hard | Δ (CI) | p(Δ>0) | reading |
|---|---:|---:|---|---:|---|
| region | 0.3576 (top-1 0.5108) | 0.3583 (0.5104) | **+0.00074** [−0.00384, +0.00534] | 0.63 | CI spans 0 — **neutral** |
| temporal | 0.3292 (top-1 0.4998) | 0.3319 (0.5039) | **+0.00273** [−0.00212, +0.00812] | 0.871 | CI spans 0 — **neutral** |

The confirm stage does not rescue pseudo-labelling. Neither scheme's CI excludes zero; the point
estimates are +0.0007 and +0.003 macro-F1, an order of magnitude below anything material.

### 4.3 Per-fold stability (primary)

| fold | no_pseudo | hard | soft |
|---|---:|---:|---:|
| 0 | 0.3672 | 0.3682 | 0.3769 |
| 1 | 0.3832 | 0.3846 | 0.3348 |
| 2 | 0.3783 | 0.3776 | 0.3791 |
| 3 | 0.3609 | 0.3574 | 0.3558 |
| 4 | 0.3554 | **0.3079** | **0.3221** |
| mean of per-fold F1s | 0.3690 | 0.3591 | 0.3537 |

(The mean of per-fold F1s differs from the pooled OOF macro-F1 in §4.1 — 0.3690 vs 0.3698 for
no_pseudo — because the pooled figure micro-averages over 25,000 rows while the per-fold figure
weights five folds equally. Both tell the same story.)

Hard is microscopically better on folds 0–1 and then collapses on fold 4 (−0.048). Soft collapses
on folds 1 and 4. This is not a noise-free, uniform effect: it is a couple of folds carrying a
small apparent gain and one fold taking a large loss — exactly the pattern a large sample of
teacher-labelled rows from the wrong domain would produce. The aggregate verdict is negative, and
the per-fold view explains why the average is.

---

## 5. Diagnostics (label-free, diagnostic only)

- **Coverage**: 9.7% of the BB pool on the final table; 9.9–12.8% per fold. The teacher is
  confident on a thin, AS-like slice of BB and silent on the rest.
- **Pseudo-label table**: `work/reports/pseudo_labels_final.csv` — 25,000 rows
  (ship_id, teacher_label, teacher_p_max, selected, pseudo_weight, note), **no label column**.
  Because `no_pseudo` was chosen, `pseudo_weight = 0` and `note = "not used (no_pseudo chosen)"`
  on every row: the artifact is a label-free teacher-prediction table kept for audit, not a
  training input.
- **Test-prediction shift** vs the CONFLEARN cleaned retrain: max |Δp| = **0.3695**, mean KL =
  **0.0244** (diagnostic only). Since the chosen variant is no_pseudo, no student was trained; the
  saved test matrix is the teacher re-derived on all train. The shift is reported as observed: it
  is **not** round-off, so this artifact is **not** bit-identical to `conflearn_test_probs.parquet`
  and must not be treated as a drop-in replacement. It is a Section 5 A/B artifact only, and the
  submission is unchanged.
- **Teacher-student agreement on BB**: not computed — with `no_pseudo` chosen there is no student,
  so there is nothing to compare. The log correctly omits the line.
- **BB accuracy**: **never measured and never claimed.** BB ships have no labels in this
  competition's provided data; no external labels were used and no hand-labelling was done. Every
  number above is an *AS OOD proxy* or a label-free confidence/coverage diagnostic.

---

## 6. Honest conclusion and recommendation

**Pseudo-labelling the 25k unlabelled BB tracks does not improve AS out-of-domain performance.**

1. **Primary AS OOD degrades, and not marginally.** hard −0.0152, soft −0.0194, both with CIs
   strictly below zero. The no-pseudo cleaned ensemble is the better model on the only scheme the
   project treats as the primary selection criterion.
2. **Region and temporal are neutral.** +0.0007 and +0.003 with CIs spanning zero. There is no
   scheme in which pseudo-labelling produces a defensible gain.
3. **The mechanism is visible in the selection table.** The teacher only labels the classes it
   already handles on AS (purse_seining, trawling, at_anchor, tanker_transit); the classes where
   domain adaptation would matter (longlining, rendezvous_wait, research_survey, mpa_fishing) get
   zero confident pseudo-labels. Adding 2.4k confidently-labelled, AS-like BB rows re-weights the
   student toward classes it already knows and perturbs the class balance that CONFLEARN's
   cleaned weights were tuned to produce — at_anchor and purse_seining in particular are
   over-represented in the pseudo set.
4. **No BB accuracy claim is made or possible.** BB has no labels. Any statement that pseudo-
   labelling "improves BB" would be unmeasured; this report makes none.

**Recommendation: SKIP pseudo-labelling for Section 5.** Keep the CONFLEARN `soft_conflict`
cleaned ensemble as the Section 5 base (nested 0.3698, +0.032 over the frozen ensemble). No
pseudo-labelling code path, no pseudo table, and no teacher-derived weights should be imported
into Section 5 features or training. The Section 5 A/B artifact exists
(`pseudo_student_test_probs.parquet`) but is **not** a candidate to ship: on the AS OOD evidence
it is the same-or-worse model, and its test matrix differs from the cleaned retrain.

Two smaller conclusions worth carrying forward: (a) if pseudo-labelling is ever revisited, the
binding constraint is teacher confidence on the *hard* classes, not the number of unlabelled
ships — more BB data will not help while the teacher is silent on longlining/rendezvous_wait; and
(b) the pre-registered quota caps never bound, so the confidence thresholds are doing all the
work and should be the only knob re-examined.

---

## 7. Determinism and verification status

- All selection, weighting and bootstrap code is seeded at **SEED=20261210**; bootstrap is 1,000
  paired ship-level resamples; class ordering comes from `sorted(labels)` and selection uses
  `mergesort`, so ties are broken deterministically.
- **Not re-verified in this finalize task:** the "two-run byte-identical" check. The training was
  deliberately not re-run (spec step 1), so only a single logged run exists here. Determinism is
  argued from the fixed seeds / deterministic ordering, not demonstrated by a second run in this
  report. The earlier CONFLEARN and ENSEMBLE tasks did establish byte-identical two-run behaviour
  for the same underlying recipe.
- **Verified directly for this report:** the six `[PASS]` self-checks in `pseudo_output.txt`; the
  2,425 selection total and the 12-class distribution by recount on `pseudo_labels_final.csv`;
  the 25,000-row / 6-column shape and the absence of a label column; the md5 of
  `pseudo_labels_final.csv` (`67356ce4…`, matches the manifest); and every headline number against
  `pseudo_nested.csv`, `pseudo_bootstrap.csv`, `pseudo_ood_schemes.csv` and `pseudo_folds.csv`.

Self-checks from the run, verbatim:

```
[PASS] no-pseudo student reproduces the CONFLEARN cleaned OOF (5.00e-09)
[PASS] pseudo pool = 25,000 unlabelled BB only; test never pseudo-labelled
[PASS] pseudo-label table covers exactly the 25k unlabelled ships
[PASS] rare classes selected only at p >= 0.99
[PASS] every selected pseudo-label meets its pre-registered class threshold (>= 0.90 minimum)
[PASS] teacher never saw fold k's labels (nested protocol; structure enforced in code)
```

---

## 8. Artifacts and md5 manifest

| path | content | rows | md5 | tracking |
|---|---|---:|---|---|
| `work/scripts/pseudo_label.py` | the pipeline | — | — | **tracked** |
| `work/reports/pseudo_labels_final.csv` | label-free teacher predictions on the 25k BB ships; 2,425 selected; `pseudo_weight = 0` (no_pseudo chosen) | 25,000 | `67356ce446a28922ba96a6c42d9564e0` | **tracked** |
| `work/reports/pseudo_output.txt` | deterministic run log, all checks PASS | — | — | **tracked** |
| `work/reports/pseudo_selection_summary.csv` | per-class selection audit, fold 0 | 18 | — | **tracked** |
| `work/reports/pseudo_distribution.csv` | per-class selection audit, full train | 18 | — | **tracked** |
| `work/reports/pseudo_nested.csv` | primary nested variant metrics | 3 | — | **tracked** |
| `work/reports/pseudo_ood_schemes.csv` | region / temporal variant metrics | 4 | — | **tracked** |
| `work/reports/pseudo_bootstrap.csv` | paired bootstrap Δs | 4 | — | **tracked** |
| `work/reports/pseudo_folds.csv` | per-fold macro-F1 / top-1 | 29 | — | **tracked** |
| `work/reports/pseudo_per_class.csv` | per-class P/R/F1 by variant | 54 | — | **tracked** |
| `work/reports/pseudo_manifest.csv` | artifact manifest | 5 | — | **tracked** |
| `work/reports/pseudo_student_oof_probs.parquet` | chosen-variant nested OOF (no_pseudo) on primary folds | 25,000 | `1019940699142287eb5060105c395db8` | gitignored, regenerable |
| `work/reports/pseudo_student_test_probs.parquet` | teacher test probs on all train; no label column; Section 5 A/B only | 15,000 | `b34c4ca03339e6000637f2b72635776b` | gitignored, regenerable |
| `work/reports/conflearn_cleaned_labels.csv` | cleaned weights base (CONFLEARN `ec5e550`) | 25,000 | `092d5c5af990697ae3a533a8bddf27f6` | tracked (W-CL-1) |
| `work/reports/conflearn_test_probs.parquet` | no-pseudo reference for the test-shift diagnostic | 15,000 | `a6eae192a6681d6a1c35212f86982e2a` | gitignored, regenerable |

The two student parquets are large and gitignored (`*.parquet` in `.gitignore`), regenerable from
the committed script; they are committed nowhere and are not a submission change. Data files are
untouched; no FE2/G8/Section 5 artifacts were modified.

---

## 9. E1–E10 audit

| gate | status | evidence |
|---|---|---|
| **E1** as-of temporal joins | **inherited** | consumes committed FE1/base features and the committed CONFLEARN weights and OOF probabilities; no new side-table join and no new as-of filter is introduced |
| **E2** nested cross-fitting | **respected, centrally** | per outer fold k: teacher trained on folds ≠ k only; its cleaning plan is re-derived on folds ≠ k through `conflearn.py`'s own code path; student sees fold k only at evaluation, against ORIGINAL labels. The no-pseudo student reproduces the committed CONFLEARN cleaned OOF at 5.00e-09, proving the nested loop is the same one CONFLEARN validated. The only whole-train artifacts are the disclosed full-train teacher (for the Section 5 A/B table) and the label-free pseudo table — neither is used for variant selection |
| **E3** pair-label discipline | **n/a / respected** | no partner labels anywhere; C1 fold grouping untouched; selection operates on ship-level teacher probabilities |
| **E4** reproducibility | **honoured** | seeded (20261210), `mergesort` tie-breaking, deterministic log; script committed. Two-run byte-identity not re-run here (see §7), and the stray `-l` file was removed from the repo root |
| **E5** Kaggle privacy | **n/a / honoured** | no token, no upload, no external AIS data, no pretrained AIS weights |
| **E6/E7** sentinels / duplicates | **inherited** | no new ping-level computation; features consumed as committed |
| **E8** uniform weights / thresholds | **respected** | class-balanced training weights preserved; pseudo rows are class-balanced and mass-capped at 0.5× AS mass; no class-prior weighting; no label smoothing; rare classes restricted to p ≥ 0.99 and actually got zero selections |
| **E9** sample_submission / LB | **honoured** | never read as signal; no leaderboard; submission unchanged; no test pseudo-labelling (pool asserted to be the 25,000 unlabelled BB ships) |
| **E10** audit | **this table** | label reads are exactly the TRAIN-only target/evaluation the spec authorises under W-PSEUDO-1; pseudo-labels are model predictions, never labels; the label-free table creates no feature and touches no test ship |

**W-PSEUDO-1 (standing waiver):** `train_labels.csv` is read only as the supervised target and the
evaluation reference for **TRAIN** ships. Pseudo-labels are **teacher predictions on the 25,000
unlabelled BB ships** — never on the 15,000 test ships, never derived from `sample_submission`,
external AIS data, leaderboard feedback, or hand-labelling. The nested teacher protocol guarantees
a pseudo-label used to train fold k's student cannot encode fold k's labels. The pseudo-label
table is label-free, is never imported as a feature at inference, and — because `no_pseudo` was
chosen — carries `pseudo_weight = 0` on every row.
