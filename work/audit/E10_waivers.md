# E10 — Waivers and audit log

Every deviation from E1–E10 must be recorded here with a reason. A silent deviation is a
blocker (plan §9).

---

## W1 — Label-free diagnostic adversarial LightGBM (A2, `work/scripts/a2_part5b_adv.py`)

**What:** a 5-fold `LGBMClassifier` was fitted with a *synthetic* target (AS ship = 0,
BB ship = 1) to measure the Arabian-Sea ↔ Bay-of-Bengal feature shift. Result: AUC **0.9322**.

**Why it is allowed:** the competition label (`train_labels.csv`) was **never opened**. The
target is a *constructed* domain flag, not a class label. No label-derived statistic is
produced. The metric (AUC) inherently requires a fitted model, so no model-free substitute
would answer "how separable are the two seas?".

**Constraints imposed (binding on A3/A4/A5):**
- The 12 per-ship aggregates this script computes —
  `n_raw, n_dedup, rssi_mean, rssi_med, wind_mean, wave_mean, cur_mean, dshore_mean,
  depth_mean, sog_mean, sog_max, night_frac` — are **DIAGNOSTIC-ONLY**.
- **A3 and A4 MUST NOT import these aggregates as production features.** Production
  sea-relative versions are fit per-fold inside A5's nested protocol (E2/W3), never imported
  from this diagnostic.
- The finding itself (strong shift; dominant features `sog_mean`, `depth_mean`, `sog_max`,
  `dshore_mean`, `cur_mean`, `wind_mean`) is used only to *justify* relativisation and
  cross-sea validation, not to select laundered features.

**Status:** waived, acknowledged. No label touched.

---

## W2 — `sample_submission.csv` format inspection (A2)

**What:** `sample_submission.csv` was read once to confirm its shape (15,000 rows, columns
`id,label`, one distinct placeholder label `cargo_transit`).

**Why it is allowed:** this is a **format** check, not a signal. E9 forbids using the labels as
signal; a single repeated placeholder carries no information.

**Constraint imposed:** **any future format check must use
`pd.read_csv(..., usecols=['id'])`** so the `label` column is never even loaded. Recorded here
so A6's submission-format audit follows it.

**Status:** waived, acknowledged. No signal used.

---

## Non-waivers (deliberate non-actions, per spec)

- A2 did **not** `git commit` (the A2 spec said not to). Not a deviation.
- A2 built **no** production features, model, or submission. Not a deviation.
- A2-FIX writes only docs/scripts/reports/config/README. Not a deviation.

---

## E1–E10 audit log

| gate | A1 | A2 | A2-FIX | notes |
|---|---|---|---|---|
| E1 as-of | n/a | AUDITED (counts only) | plan N2 corrected; STRICT rule propagated to all 5 surfaces | 16.9% train port_calls ≥ track start; registry strict `date < date(track_start)` UTC excludes **84/21/24** (2/0/0 same-day + 82/21/24 later-day; loose = 82/21/24) |
| E2 nested cross-fitting | n/a | not exercised | not exercised | diagnostic adv. model is not the protocol |
| E3 pair-label discipline | n/a | n/a (no labels) | n/a | — |
| E4 reproducibility | env verified | .gitignore + `-l` removed | repo structure + uv.lock + 1 commit | — |
| E5 Kaggle privacy | n/a | .gitignore excludes kaggle.json | README documents private notebook | token never handled |
| E6 sentinel masking | n/a | QUANTIFIED (5.00/14.51/0.60%) | carried into plan | — |
| E7 duplicate aggregation | n/a | QUANTIFIED (0.99%, exact pairs) | carried into plan | — |
| E8 uniform/balanced weights | n/a | supported by prior shift | carried into plan | no model run |
| E9 no sample_submission/LB signal | n/a | HONOURED (see W2) | usecols=['id'] rule set | — |
| E10 audit log | this file | this file | this file | — |

**Label access:** `train_labels.csv` has **never been opened** by A1, A2 or A2-FIX. Verified by
grep of every script/report in `work/` — no `train_labels` read calls exist.

---

## W3 — Intentional `train_labels.csv` read for B2 diagnostic EDA (authorised scope)

**What:** B2 (`work/scripts/b2_label_type_puzzle.py`) reads `train_labels.csv` to study the
label ↔ registry-type puzzle over the 25,000 **training** ships.

**Why it is allowed:** the B2 dispatch explicitly authorises exactly one such task, restricted
to diagnostic EDA on training ships. Every label-derived table is marked **DIAGNOSTIC ONLY** in
`work/reports/B2_report.md`.

**Constraints imposed (binding):**
- No label statistic on unlabelled/test ships (they are never read in B2).
- No label-derived value is used as a feature, prior, threshold, pseudo-label, model input or
  hand-assigned test label. No model is trained in B2.
- `sample_submission.csv`, leaderboard and the Kaggle token are never used.

**Status:** waived, acknowledged, scoped to B2 only. A3/A4/A5 must not import any B2
label-derived aggregate.

---

## W4 — B2-FIX procedural deviation: disclosed byte-identical reproducibility re-run (WAIVED)

**Deviation:** the B2-FIX worker re-opened `train_labels.csv` to re-run the already-committed
`work/scripts/b2_label_type_puzzle.py` for the item-6 `diff -q` reproducibility check, despite the
B2-FIX task's literal "do NOT open `train_labels.csv` again" rule.

**Decision: WAIVED** (coordinator's explicit decision).

**Rationale:**
- It was a faithful re-execution of a diagnostic already authorised under **E10 W3**.
- The output was **byte-identical** to the committed
  `work/reports/b2_label_type_puzzle_output.txt` (`diff -q` clean).
- It produced **no new label-derived statistic, feature, model input, or test path**, and the
  script performs **no write** to any data file.

**Standing rule (binding on all future tasks):**
> Re-running an already-committed diagnostic **solely** for byte-identical reproducibility
> verification is permitted **if disclosed in the task report**. This is **NOT** a precedent for
> ad-hoc label reads — any **new** label analysis still requires a **fresh explicit
> authorisation**, and such a re-run may not create any new label-derived artifact (feature,
> prior, threshold, pseudo-label, model input).

**Status:** waived, acknowledged.

**Precision on scope (clarified in B3):** the **WAIVER itself is one-off** — it excuses only the
single B2-FIX re-run described above. The **STANDING RULE** is separate and prospective: it
*governs* future disclosed byte-identical reproducibility re-runs, so each such re-run is
permitted *only if* it is disclosed in the task report and creates no new label-derived artifact.
The standing rule does **not** re-waive the B2-FIX deviation retroactively, and it is **not** an
open licence for label reads of any other kind.

---

## W-B4-1 — B4 pairwise diagnostic: TRAIN-only label use (WAIVED)

**Deviation:** the B4 pairwise-event verification (`work/scripts/b4_pair_events.py`) reads
`train_labels.csv` to tag which TRAIN ships carry the four pairwise classes
(`fuel_transfer`, `catch_transshipment`, `rescue_assist`, `identity_swap`), so the detector can be
measured (precision/recall, ship-level coverage, per-class percentiles, identity_swap stitch).

**Scope and guarantees:**
- Label use is **TRAIN-only** and **DIAGNOSTIC ONLY**. Labels identify known TRAIN pairs; no
  label statistic is computed on unlabelled or test ships (no labels exist there and none are read).
- **No** label-derived threshold, prior, pair flag, "true partner" value or any other label-derived
  quantity is written to a feature file, used as a model input, or used in any prediction / test
  path. No model is trained in B4. No test ship is hand-labelled and no submission is written.
- The reusable pair source `work/reports/b4_episodes_full.csv` is **LABEL-FREE**. Label tags live
  only in `work/reports/b4_episodes_diagnostic_full.csv`, which is marked DIAGNOSTIC ONLY and must
  never be imported by A3/A4.
- **Production thresholds must be refit per fold under E2**, and reciprocity at inference comes
  only from predicted probabilities (E3).

**Status:** waived, acknowledged, scoped to B4 only. A3/A4/A5 must not import the
`b4_episodes_diagnostic_*.csv` label-tagged file.

---

## W-C1-1 — C1 CV design: TRAIN labels used ONLY to stratify fold assignment (WAIVED)

**Deviation:** `work/scripts/c1_make_folds.py` reads `train_labels.csv` to supply `y` to
`StratifiedGroupKFold` so each CV fold approximates the global class distribution (needed for
stable macro-F1 OOF estimates).

**Scope and guarantees:**
- Labels are used **ONLY** to stratify **train** fold assignment. No label statistic is exported
  in any fold file, feature, model, prediction or test path.
- Fold files (`c1_folds_primary.csv`, `c1_folds_region.csv`, `c1_folds_temporal.csv`) contain
  **only** `ship_id, fold, split_type` — no label column (asserted in the script).
- The primary CV groups are built from the **label-free** `b4_episodes_full.csv` only; the
  label-tagged `b4_episodes_diagnostic_full.csv` is **never imported**.
- No unlabelled/test labels exist and none are inferred; no submission; no external data.

**Status:** waived, acknowledged, scoped to C1. Downstream E2 MUST consume these folds (not make
random ones) and must not add any label statistic to a feature/test path.

---

## W-C2-1 — C2 label-free adversarial validation (RECORDED, no deviation)

**What:** `work/scripts/c2_adversarial_validation.py` fits a *domain* discriminator
(AS = 0 / BB = 1) over 51 per-ship candidate features on all 65,000 ships, re-runs it on the
pruned and on the per-sea-relativised sets, and emits `work/reports/c2_feature_manifest.csv`
(DROP / RELATIVISE / KEEP). Results: full 1.0000, pruned 0.9999, pruned+relativised 1.0000,
KEEP-only 0.8007 +- 0.0030, BB-internal sanity 0.5039 +- 0.0068 (post-C2-FIX values; see
`work/reports/C2_report.md` and `work/reports/C2_FIX_report.md`).

**Why no waiver is required:** `train_labels.csv` was **never opened** and no label statistic,
prior, threshold, pseudo-label or model input was produced. The target is a constructed domain
flag, exactly as in E10 W1. The same constraints as W1 apply and are extended:

- The 51 candidate aggregates and the cached matrix
  (`work/reports/c2_candidate_matrix.parquet`) are **DIAGNOSTIC-ONLY**. A3/A4/A5 **MUST NOT**
  import them as production features; production sea-relative versions are fit per fold under
  E2/W3.
- The discriminator is never used as a feature, a stack input or a prediction, and no submission
  is produced.
- `sample_submission.csv`, the leaderboard and the Kaggle token were not used.

**Status:** recorded (not a deviation). No label touched.

---

## W-C3-1 — C3 noisy-label harness: TRAIN labels as target + evaluation reference (AUTHORISED)

**What:** `work/scripts/c3_noisy_eval.py` reads `train_labels.csv` and uses it in exactly two ways:
(i) as the **supervised target** for the OOF ensemble, and (ii) as the **evaluation reference**
for the macro-F1 / per-class / clean-subset / noise diagnostics.

**Why it is allowed:** the C3 dispatch explicitly authorises supervised training and evaluation on
**TRAIN ships only**. Without labels there is no noisy-label evaluation task at all.

**Scope and guarantees (binding on every later worker):**
- Labels are **TRAIN-only**. Unlabelled/test ships are never labelled, never pseudo-labelled and
  never hand-labelled; no test-side label statistic exists or is inferred.
- **No label-derived feature, prior, threshold or model input.** The feature set is gated by the
  committed C2 manifest (KEEP as-is, RELATIVISE as a per-fold/per-sea quantile, DROP never).
- Class-balanced sample weights are computed **inside each training fold** from that fold's
  training labels only (E2): no global prior, no empirical-prior weighting (E8).
- The **clean subset** (agreement >= 2/3 and prob(given) >= 0.7, with 0.5/0.8 sensitivity) is
  **diagnostic/optimistic only**. It is computed on OOF predictions and is **never** used for model
  selection, tuning, thresholding or training. Selection between settings uses standard OOF
  macro-F1 only.
- `work/reports/c3_likely_mislabels.csv` and `c3_oof_probs.parquet` are **DIAGNOSTIC-ONLY**. They
  must never be imported as features/priors/thresholds and must never be turned into a relabelled
  training set.
- `sample_submission.csv`, leaderboard, external data and the Kaggle token are never used; no
  submission is produced.

**Status:** waived, acknowledged, scoped to C3 only.

---

## W-FE1-1 — FE1 licence features are sector/date-only; no per-ping gear field exists

**What:** `work/scripts/fe1_featurize.py` matches `licences.csv` to pings on
`(ship_id, canonical sector_id, ping date)` with `valid_from <= date <= valid_to`. It does **not**
evaluate gear at ping level, because the AIS ping stream carries **no active-gear field** — only
`sector_id` and `gear` exist in the licence table.

**Consequence, stated so it cannot be mistaken for full E1 compliance:**
- `licence_cover_share`, `licence_expired_share`, `licence_other_sector_share` are
  **sector-and-date** quantities. A licence that is valid for the sector and date but for a
  *different gear* counts as covered.
- `licence_n_gears` is a **static attribute of the licence rows** a ship holds, not a per-ping
  gear observation.
- No feature claims "fished without a valid gear licence".

**Why no waiver was needed for anything else:** E1's as-of requirements are fully met for the
joins the data can answer — `port_calls` (`departure < track_start`), `registry_history`
(strict UTC `date < date(track_start)`), `destination` (per ping, never backfilled).

**Status:** recorded waiver, acknowledged. Any downstream model that reports a
"gear-unlicensed fishing" signal must state that it is a sector/date proxy.

---

## W-FE1-2 — `OUT_OF_GRID` sector bucket

**What:** ~19 % of train pings (16.3 % unlabelled/test) fall outside the 2-degree sector grid in
`sectors.csv` (routes and offshore transit). Those pings carry the sentinel sector id
`OUT_OF_GRID` and are **excluded** from the licence denominators (they are counted separately in
`licence_out_of_grid_share`), never attributed to "other sector".

**Why:** attributing an ungridded ping to "fished without a licence for this sector" would
fabricate a label from an absence of geometry. They remain included in
`n_sectors_visited` / `sector_entropy` / `gap_across_sector_n` as a distinct area, consistently.

**Status:** recorded; no deviation from E1 (nothing post-hoc is used).

---

## W-FE1-3 — dt/gap features are computed on the raw ping timeline (E7 residual, N2)

**What:** `AGG_SQL` derives `dt_med/p90/p95/max`, `gap_gt1h…gt24h`, `gap_step_km_max` and
`gap_implied_kmh` from the **raw** ping rows, so the ~0.99 % duplicate `(ship_id, ts)` rows
contribute `dt = 0`. Measured on train: 44,931 of 4,513,039 consecutive steps are dt = 0
(0.996 %); de-duplicating moves per-ship `dt_med` for 18,194/25,000 ships, mean 861.3 s → 865.8 s
(+0.5 %), largest single-ship change 486 s.

**Why not "fixed":** E7 requires that duplicates must not *inflate* coverage/ping-rate — and they
do not: every coverage, rate, sector and licence feature uses the de-duplicated point table
(`read_points`), and raw counts appear only as counts (`n_raw`, `dup_share`). Re-deriving the
whole raw timeline per feature would change the C2 manifest baselines without improving the
signal, so the caveat is documented in the module docstring and above `AGG_SQL` instead of being
silently absorbed.

**Status:** recorded deviation, bounding the effect at +0.5 % on `dt_med`. Any downstream claim
about reporting cadence should be read as "raw-ping cadence including duplicate timestamps".

---

## W-FE1-4 — dynamic licence shares are NaN, not 0, for ships with no in-grid licence row

**What:** `licence_cover_share`, `licence_expired_share`, `licence_other_sector_share` and
`licence_out_of_grid_share` are set to NaN for the **126 ships** whose licence rows are all
off-grid (train 45 · unlabelled 52 · test 29). Those ships keep `licence_has_any = 1` and their
static counts (`licence_n_rows`, `licence_n_sectors`, `licence_n_gears`); a further 8 ships with no
in-grid ping are NaN by division, so **134 ships** in total carry NaN dynamic shares.

**Why:** reporting 0 % coverage for a ship that holds licences which cannot cover any modelled cell
is a false "licensed and compliant" signal. The dynamic block is undefined, and downstream models
must read `licence_has_any` (and the static counts) to distinguish "holds nothing" from "holds
something off-grid".

**Deliberate asymmetry:** `licence_out_of_grid_share` stays **defined** for ships with no licence
row at all. It is a ping-side spatial share (where the ship went), not a statement about holdings,
and dropping it for 37,336 ships would destroy a real signal.

**Status:** recorded; enforced by six validation checks
(`all-off-grid licensed ships = 126`, all four shares NaN for them, `has_any = 1`, static counts
populated, only the 8 no-in-grid-ping ships otherwise NaN, and every other ship fully defined).
