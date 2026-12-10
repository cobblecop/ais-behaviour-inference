# Dark Fleet ML Challenge 2 — PLAN v2 (PATCHED, pre-code)

Status: authoritative. Supersedes the original plan in `work/specs/REVIEW_spec.md`, which is retained only as the auditor's target. This version integrates all findings from the fresh-eyes review (task_a4ae7d122c80): 5 BLOCKERs, 13 WARNINGs, 5 NOTEs and the 3 required changes. No code has been written yet. Any future worker spec MUST paste `work/docs/MANDATORY_SPEC_BLOCK.md` verbatim.


**PROJECT SEED POLICY (binding):** the ONE project seed is **SEED=20261210** for every split, model, resampling and bootstrap (numpy, sklearn, LightGBM, XGBoost, CatBoost, torch, KMeans). Never use 42 or any other seed anywhere in this project.

**Owner-fold leakage guard (binding, E2):** 182 `owner_id`s have ships in more than one
primary CV fold (`work/reports/c1_owner_fold_guard.csv`, columns ship_id/owner_id/fold). For any
ship in that file, **owner-derived features MUST NOT be used** — that includes owner fleet size,
owner mean registry-change counts, owner type entropy, shell-owner (`owner_num`-like) flags, and
any other aggregate computed over an owner's fleet. Rationale: such a feature computed over an
owner that straddles folds leaks validation ships into training via their owner-mates. The
validated primary folds are kept unchanged; if an experiment needs owner features for guarded
ships, E2 must instead run an alternative fold variant that forces every owner-mate into one
(larger) component and report the comparison. This policy is enforced by joining the guard file
and masking owner features for the listed ships. **Footprint:** the guard covers **15,605 /
25,000 = 62.4 %** of train ships, so owner-family features are usable on only ~37.6 % of
ships under the primary folds. A forced-owner sensitivity variant
(`work/reports/c1_folds_primary_forcedowner.csv`) was built: unioning all owner-mates with no
cap collapses to a 22,125-ship giant component and makes two rare classes fall below 8/fold,
so it is **COMPARISON-ONLY and CURRENTLY UNSAFE** — E2 keeps the capped primary folds and masks
owner features via the guard (the binding default). Any alternative fold variant must be
demonstrated SAFE (all classes >=8 per fold, no pair split) before use; merely comparing it does
not authorise modelling on it.

**CV design (from C1, binding):** E2 MUST consume `work/reports/c1_folds_primary.csv`
(StratifiedGroupKFold seed 20261210, groups = capped encounter+owner components). The
leave-one-region-out and temporal-holdout files are OOD stress tests, not the primary split.

---

## 0. NON-NEGOTIABLE ENFORCEMENT CONTRACT

These are gates, not suggestions. A task that violates any of them is to be stopped and redone.

- [ ] **E1 — As-of temporal joins everywhere.** No side-table value from after the ping/track time may enter a feature. `port_calls` filtered to `departure < track_start` (prefer `arrival < track_start`), never overlapping the track; `licences` require `valid_from <= ping_date <= valid_to` plus sector and gear match at that ping; `registry_history` require **`date < date(track_start)` in UTC (STRICT)** — i.e. `CAST(registry_history.date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)` — which excludes **84/21/24** rows in train/unlabelled/test (2/0/0 same-day + 82/21/24 later-day; the loose `date < track_start` would exclude only 82/21/24); `destination` taken per-ping, never backfilled from the final value. This closes BLOCKER B1 and WARNING W12.
- [ ] **E2 — One nested cross-fitting protocol for every label-derived artifact.** Outer folds for scoring; inner K-1 folds to fit cleaners, noise matrices, sample weights, OOF meta-features, z-score normalizers, thresholds/multipliers and prior estimates. A row's own fold is never used to produce anything that is fed to a model predicting that row. Model is cross-fitted again after cleaning. Closes B2, W1, W2, W3, W5.
- [ ] **E3 — Pair-label discipline.** Partner features come from partner pings and registry only. A partner's `train_labels.csv` value is NEVER a feature. Pair labels are targets only. Reciprocity at inference is enforced from predicted probabilities, never from labels. Folds group encounter pairs (see §2). Closes B3.
- [ ] **E4 — Reproducible, rule-clean deliverable.** `git init`, `.gitignore` the raw data, commit code + `uv.lock` + the private Kaggle notebook; remove the stray `-l` file; pin the environment in THIS workspace (`/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`), not the sibling project. Closes B4.
- [ ] **E5 — Kaggle privacy.** Kaggle dataset and notebook PRIVATE; upload only provided data; no external AIS data; no weights pretrained on AIS data; generic pretrained libraries/models are allowed; notebook included in the write-up; token never in chat, repo, logs or specs. Closes B5.
- [ ] **E6 — Sentinel masking.** `heading=511`, `rot=-128`, `nav_status=15` are missing markers, never numeric values; mask before computing slip, turn rate, status consistency. (W13)
- [ ] **E7 — Duplicate aggregation.** `(ship_id, ts)` duplicates (~0.99%) are aggregated, not blindly dropped; raw duplicate count is a feature but coverage/ping-rate features are computed on deduplicated data. (W11)
- [ ] **E8 — Uniform/balanced class weights, per-class thresholds.** Never weight by empirical train priors for a macro-F1 objective; avoid label smoothing that flattens rare classes. Rare classes get separate binary detectors, not softmax-only treatment. (W8, W4)
- [ ] **E9 — Never use `sample_submission.csv` labels or leaderboard feedback as signal.** It is 15,000 placeholder `cargo_transit` rows only. Format check: exactly 15,000 rows, columns `id,label`, exact 18 spellings. (N1)
- [ ] **E10 — Audit log.** Every task records which of E1–E9 it touched, with the exact filter/protocol used. Deviations require an explicit waiver in the log.

---

## 1. VERIFIED DATA FACTS (from A1 + reviewer)

- Ships: train 25,000 (Arabian Sea, 2026-06-01..08-30), unlabelled 25,000 (BB, 2026-09-29..11-29), test 15,000 (BB, 2026-10-01..11-29) — date ranges as measured in A2 §2 (UTC). Three ship sets are **pairwise disjoint** — verified, so unlabelled pseudo-labelling cannot leak train/test labels by ship_id. (N5)
- Pings: 4,538,039 / 3,171,783 / 1,898,423 rows (9,608,245 total); identical 25-column schema, `ts` int64 Unix **seconds**.
- Labels: 25,000 rows, 18 classes, counts exactly as in the original plan (cargo_transit 4441 … identity_swap 78, rescue_assist 97).
- Registry crosstabs are exact: `cargo_transit` = 2598 tanker + 1668 cargo; `trawling` = 1827 research + 1496 fishing; fishing-with-trawling 98.9% licensed vs research 0.3%; sanctions 0.938 registry changes; `owner_num>300` 29.5% vs 12.0%.
- Ports P01–P06/R01 (AS), P11–P16/R02 (BB); MPAs ZAS1–5 / ZBB1–5; 56 sectors per sea.
- `registry_history` is **NOT** de facto safe, and the same-day boundary is now fixed by an explicit **strict** rule.
  **Enforced E1 boundary (STRICT, UTC-pinned):** keep a change only if
  `registry_history.date < date(track_start)` compared as **UTC calendar dates**, i.e.
  ```sql
  CAST(registry_history.date AS DATE)
      < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)
  ```
  pandas equivalent (must match DuckDB exactly) — **Series-safe** form:
  ```python
  pd.to_datetime(ts, unit='s', utc=True).dt.normalize()
  # equivalent: .dt.tz_convert('UTC').dt.normalize()  (utc=True above already makes it UTC)
  ```
  *(DatetimeIndex-only, not for a Series: `pd.DatetimeIndex(...).tz_convert('UTC').normalize()`.)*
  Under this rule a change on the **same calendar day** as track start is **EXCLUDED** (not as-of).
  **Excluded-row counts (the mandatory filter):** **84 / 21 / 24** changes in
  train / unlabelled / test, of which **2 / 0 / 0** are same-day (same calendar day as
  track_start — dropped only by this strict rule) and **82 / 21 / 24** are on later days
  (post-track under any rule).
  *(For the record, the alternative loose rule `date < track_start` with the date taken at
  midnight — same-day INCLUDED — would exclude only the later-day rows, 82 / 21 / 24; the
  strict rule above is the one enforced because a same-day re-flag/rename cannot be assumed
  to precede the first ping.)* (N2 — corrected in A2-FIX, boundary tightened in DOC-FIX)
- Environment: `pyarrow 26.0.1`, `polars 2.2.0`, `duckdb 2.0.1`, `shapely 2.2.0`, `optuna 5.1.0`, pandas 3.1.2, numpy 2.5.5, torch 2.15.0+cpu, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10, sklearn 1.9.1. Local has no GPU; Kaggle GPU available (E5).

---

## 2. VALIDATION DESIGN — ANSWER TO THE CV QUESTION

**Use StratifiedGroupKFold as the primary scheme, not plain GroupKFold.**

Why: the metric is macro-F1 over 18 classes with extreme imbalance — `cargo_transit` 4,441 vs `identity_swap` 78 and `rescue_assist` 97. Plain `GroupKFold` preserves groups but not class counts per fold; with ~15 rare-class ships per fold by chance, some folds get 0–5, making OOF probabilities, threshold tuning, noise estimation and per-class F1 wildly unstable. `StratifiedGroupKFold` keeps encounter groups intact while approximating the global class distribution in each fold, which is what macro-F1 needs.

Caveats and the exact recipe:
- Groups = connected components of the encounter graph (pairs that met must be in the same fold). Cap component size: build edges only for `min_dist <= 1 km` and `duration >= 10 min` (and for `identity_swap` the cross-track stitch pairs), then take connected components; if any component contains more ships than a cap (e.g. 100), fall back to **pair-level grouping** — union only the actual encountering pairs, keep each pair whole, distribute pairs across folds — so no single fold is swallowed by one giant component. Log whichever grouping was used.
- Apply stratification by the 18-class label; audit each fold's class counts and abort if any fold has fewer than ~8 examples of a rare class. If stratification fails because a class is too small, reduce to 3 folds or use repeated stratified group CV rather than dropping stratification.
- Use **repeated** stratified group CV (e.g. 5 folds × 2–3 seeds) for rare-class estimates; report mean ± spread. (W4)
- Complement, do not replace, with: leave-one-region-out inside AS, a temporal holdout on the last 3 weeks of AS, and adversarial validation (train AS vs unlabelled+test BB). This is the only honest proxy for the sea/season shift. (W6)
- Nesting: outer folds above; inner K-1 folds inside each outer training set for every label-derived artifact (E2). OOF meta-features are generated strictly from inner models.
- Adversarial-validation feature pruning: drop or relativize raw lat/lon, raw port/sector/zone IDs and raw weather; keep sea-relative versions (§3 group 7).

---

## 3. FEATURE ENGINEERING (all groups, patched)

All features are computed per ship; every side-table join obeys E1; sentinels obey E6; duplicates obey E7; no raw coordinates or region IDs.

1. **Track hygiene / reporting.** Ping counts (raw and deduplicated), duplicate fraction, unique timestamps; track hours; `dt` median/p90/p95/max and gap fractions >1/3/6/12/24h; implied gap speed and distance jumped; gap-across-sector/MPA; gap `receiver`/`rssi` context and local reception density from **all ships in that sea** (train for AS; unlabelled+test for BB) to separate deliberate `going_dark` from coverage loss; `rssi`-vs-`dist_shore_km` correlation and T/S anomalies for `gps_spoofing`; unique firmware/ais_class/msg_type/dim_bow/dim_stern/draught/destination counts mid-track; `dim_bow+dim_stern` vs registry length mismatch. All computed after sentinel masking.
2. **Kinematics.** Haversine step speed, `sog - calc_sog`, acceleration/jerk, heading–COG slip, COG–current alignment, `sog - current_speed`, `rot` vs actual angular rate, net/gross straightness and windowed straightness, spatial variance/hull area. Signatures: survey regular parallel lines + sharp turns vs slow trawl; purse-seine cumulative ±360° loops + speed collapse; longlining 3-phase set/soak/haul + revisit overlap; drifting `nav_status=2` + current alignment; `at_anchor` tight swing circle near coast/anchorage; `rendezvous_wait` far-offshore loiter.
3. **Stated vs observed.** `nav_status=1/5` while `sog>2`; `nav_status=0` while `sog<0.5`; fishing pattern without `nav_status=7`; per-ping declared destination normalized and checked against bearing/closing distance to that port (E1: as-of); night/day differences in sog, slow share, gap rate, MPA fishing.
4. **Spatial side tables (E1 enforced).** Point-in-polygon MPA per ping; `frac_in_mpa`, `frac_slow_in_mpa` (separates fishing from fast transit), distance to MPA boundary; per-ping sector/date/gear licence match, expired / other-sector / other-gear flags; distance to commercial/fishing ports and offshore anchorage; `port_calls` counts/durations/last-port sea/time-since-departure **only from calls with departure < track_start** and none overlapping the track.
5. **Registry / owner network.** Length, tonnage, year built, has_imo, tonnage/length, draught stats + mid-track change; `n_flag`/`n_name` changes and days since change with **`date < date(track_start)` in UTC (STRICT; 84/21/24 excluded)**; owner fleet size, `owner_num>300` shell flag, owner mean reg changes, owner type entropy — all from registry only, zero label use.
6. **Multi-ship encounter graph (E3 enforced).** Build over train (25k AS) and over unlabelled+test (40k BB). Per W9, use DuckDB time-bucket + geohash/grid-cell self-join (not per-ping KDTree over 9.6M rows), prefilter to slow/loitering or gap-adjacent ships, cap candidate pairs. Reconstruct encounter episodes with min distance, duration, relative speed, COG alignment, shared slow time. Features: partner count, closest partner, duration, distance to shore/depth at encounter, partner **vessel_type from registry only**, draught delta across encounter, pre-encounter dark/gap. `identity_swap`: cross-track stitch score `d(A_before,B_after)+d(B_before,A_after) << self-continuation error` plus reciprocal dim/firmware/ais_class change. Pair labels are targets only; reciprocity from predicted probabilities only (E3).
7. **Weather / sea-relative features.** `sog/(current_speed+0.1)`, `sog - current_along_cog`, within-sea z-scores/quantiles of dist_shore, depth, rssi (T and S separately), wind, wave, current. Fit AS statistics **per fold** (E2/W3); BB statistics from unlabelled+test only (label-free).
8. **Learned representations.** Masked-ping reconstruction autoencoder / 1D-CNN+GRU over all 65k tracks — explicitly allowed because it uses **no labels** (document this, W3) — reconstruction error as a feature; auxiliary true-vessel-type classifier from trajectory+draught+dims+port calls, with registered-vs-predicted mismatch. Train on Kaggle GPU (E5); local runs are smoke tests only.

---

## 4. MODELING & NOISE (nested protocol E2)

- **Outer** StratifiedGroupKFold (§2) for scoring. **Inner** K-1 folds inside each outer training set fit: confident-learning cleaner, noise transition matrix, sample weights, OOF meta-features, normalizers, prior estimates, thresholds/multipliers. Every row's artifact comes from a model that never saw that row's fold. Final model cross-fitted again after cleaning.
- **Confident learning (W5):** high-confidence conflicts only; paired labels treated symmetrically; never delete rare-class or paired rows; validate the cleaner on a held-out outer fold before trusting it. Label noise is ~10%, not a license to rewrite labels.
- **Models:** LightGBM multinomial (uniform/balanced weights, E8) with ~20–30 Optuna trials, 3 folds, early stopping (W10); binary one-vs-rest detectors for rare classes (`identity_swap`, `rescue_assist`, `sanctions_tanker`, `gps_spoofing`, `mpa_fishing`, `unlicensed_fishing`); CatBoost; XGBoost; PyTorch CNN+BiGRU+attention with CORAL/DANN domain alignment on **Kaggle GPU only**; pairwise edge classifier on encounter pairs.
- **Class weights:** uniform/balanced and per-class decision thresholds; no empirical-prior weighting; no aggressive label smoothing (E8).
- **Compute:** local 6 cores/15 GB handle tabular + feature engineering; Kaggle private notebook handles deep models. (W10)

---

## 5. UNLABELLED BAY OF BENGAL & DOMAIN ADAPTATION

- Encounter coverage graph over unlabelled+test (40k ships) is essential: a test ship may meet an unlabelled ship. This uses no labels.
- Sea-level normalization from unlabelled+test features only.
- Pseudo-labelling: **unlabelled ships only, out-of-fold**, high-confidence, with pairwise consistency; test is never pseudo-labelled and test features never become training labels (E2/N5).
- Saerens prior adjustment: estimate BB priors from **unlabelled features only**, document the label-shift assumption; if not defensible, drop the step. Never from test predictions or leaderboard (W2).

---

## 6. POST-PROCESSING FOR MACRO-F1

- Per-class probability multipliers `w_c`, `argmax_c w_c * P(y=c|x)`; fit on inner OOF folds, score on held-out outer fold (nested, E2/W1); shrink multipliers toward 1.0, especially for classes with ~15 examples per fold. Never tune on public leaderboard or private score.
- Pairwise consistency: only from predicted probabilities (E3). For high-confidence encounter pairs, synchronize both ships' scores for the 4 paired labels; unlabelled partners can boost a test ship but are not submitted.
- Final sanity check: 15,000 rows, `id,label`, exact spellings, no placeholders from `sample_submission.csv` (E9).

---

## 7. REPRODUCIBILITY & KAGGLE (E4/E5)

- `git init` in this workspace, `.gitignore` raw `*.parquet`/`*.csv`, commit code, `uv.lock`, this plan and the Kaggle notebook; remove the stray `-l` file; record the exact venv command. Pin the environment in THIS workspace.
- Kaggle dataset and notebook PRIVATE; upload only provided data; no AIS-pretrained weights; token never stored in chat/repo/logs; notebook part of the top-5 write-up.
- A1's MD5 baseline in `work/reports/A1_env_report.md` is the integrity reference; data files stay read-only.

---

## 8. MILESTONES (no code before this v2 is accepted)

1. Finalize this v2 + mandatory spec block (now). 2. A2: EDA/A2 checks (ts unit done; confirm join keys, sentinel/duplicate stats, domain shift) under E1/E6/E7. 3. A3: single-ship features §3 groups 1–5,7. 4. A4: encounter graph §3 group 6 + E3. 5. A5: nested modeling §4 + unlabelled adaptation §5 on Kaggle GPU. 6. A6: ensemble + nested thresholding §6 + submission/format/reproducibility audit §7.

## 9. WAIVER POLICY

Any deviation from E1–E10 must be written into the task's report with a reason and the auditor's acknowledgement. Silent deviations are blockers.
