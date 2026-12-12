# Dark Fleet — leakage-safe behavioural classification of AIS vessel tracks

A spatiotemporal machine-learning project that classifies whole AIS (Automatic Identification
System) vessel tracks into **18 behavioural classes** — from ordinary cargo transit and fishing to
dark-vessel behaviours such as going dark, identity swapping, GPS spoofing, rendezvous and
transshipment, and fishing inside protected zones. Each ship is a single example; the model must
reason over its full track plus a web of static maritime context (licences, port calls, ownership,
protected areas, and encounters with other vessels). The project is built around one hard
constraint: **no information from the future may leak into a ship's features**, so the entire
pipeline is engineered for strict point-in-time correctness and honest nested cross-validation.

---

## Highlights

- **18 behavioural classes** predicted per ship from its AIS track and as-of maritime context.
- **~65,000 tracks** with 25,000 labelled examples; tracks span two geographic/seasonal domains.
- **A 108-input core matrix** (53 kept features + 55 per-sea relativised) drawn from 115 engineered
  candidates, plus encounter-graph and relational features, a learned track-embedding block, and
  40 as-of side-table features.
- **Nested-CV macro-F1 raised from 0.3294 → 0.3844** through cleaned-label weighting, a
  multi-model ensemble, specialist detectors, and per-class calibration — every gain verified with
  a paired ship-level bootstrap.

| stage | nested-CV macro-F1 |
|---|---:|
| single gradient-boosted model (108 core inputs) | 0.3294 |
| 3-member GBM soft-vote ensemble | 0.3379 |
| + confident-learning cleaned labels / soft row weights | 0.3698 |
| + CatBoost one-vs-rest ensemble add | 0.3791 |
| + per-class calibration multipliers + rescue detector (**final**) | **0.3844** |

---

## Problem framing

- **Behaviour, not position.** The target is what a ship *is doing* over a track, inferred from
  kinematics, stated intent (destination, nav status), and behavioural context.
- **Two domains.** The data covers two seas with different vessel-type mixes, seasons and
  reporting quality, so distribution shift between and within them is a first-class concern.
- **Pairwise behaviours.** Some classes (rendezvous, transshipment, rescue) are defined by a ship's
  relationship to *another* vessel, so an encounter graph is built and scored.
- **Noisy labels.** Roughly one label in ten is estimated to be wrong or ambiguous, which makes
  label cleaning and calibrated weighting a core part of the modelling, not an afterthought.
- **Label-free context.** Licences, registry history, ownership and protected areas are rich but
  only usable through strict as-of joins.

---

## Method

### As-of, leakage-safe feature engineering
Every static-table value is joined **point-in-time at each ship's track start**: port calls only
with `departure ≤ track_start`, licences only when `valid_from ≤ date ≤ valid_to` with a
sector/gear match, registry changes only with `date < track_start` in UTC. Sentinels
(`heading=511`, `rot=-128`, `nav_status=15`) are masked before any kinematic computation, duplicate
`(ship_id, ts)` rows are aggregated, and shift-prone features are **relativised per sea** so a
model cannot learn "which domain" instead of "which behaviour".

### Feature families
- **Kinematics and intent** — speed/heading/uncertainty dynamics, straightness, loitering, AIS
  gaps, night/day contrasts, distance-to-shore, and stated-destination versus observed-motion
  contrasts (intent that the track does not support is itself a signal).
- **Licence, registry and port context** — as-of licence validity and gear-sector mismatches,
  registry change velocity and flag transitions, port-call sequences and durations, protected-area
  occupancy.
- **Encounter graph** — per-ship aggregates over pairwise encounters (proximity episodes, relative
  kinematics, partner flags/types) which carry rendezvous and transshipment signal.
- **Learned track embeddings** — a self-supervised sequence encoder over per-step track features,
  producing compact per-track representations as an additional block.

### Noisy-label handling
A confident-learning-style cleaning pass estimates per-row label reliability and produces **soft
per-row weights**; these weights (fit inside training folds only) are the single largest modelling
gain, lifting the ensemble from 0.3379 to 0.3698 under nested CV.

### Nested cross-fitting with group folds
Evaluation uses **StratifiedGroupKFold on `ship_id`** so no ship (and no partner leakage) crosses
the train/test boundary. Every label-derived artifact — cleaning weights, per-class multipliers,
specialist detectors, priors — is fit **only on the training folds** for each held-out fold. A
row's own fold never contributes to its own prediction, which keeps the reported numbers honest.

### Models and calibration
A gradient-boosted ensemble (two LightGBM configurations plus XGBoost) is soft-voted with a
CatBoost one-vs-rest member added by nested weights. On top, per-class multiplicative
**calibration** plus an additive specialist score for the hardest rare class are fit with the same
nested discipline. The final prediction rule is the elementwise median of the per-fold parameters.

### Diagnostics
Adversarial validation and domain-shift diagnostics (KS/PSI between seas, leave-one-region-out and
temporal-holdout folds) are run to check that gains survive beyond the primary fold split rather
than only under one random partition.

---

## Results

The progression above is measured with nested group CV and confirmed by a paired ship-level
bootstrap (1,000 resamples, fixed seed). Gains were adopted only when the bootstrap confidence
interval excluded zero.

**What did not help (honest negatives).** Several well-motivated ideas were neutral or negative
under nested CV and were deliberately not shipped:
- group-embedding and encounter-graph blocks added to the single model moved macro-F1 by
  ≤ 0.002 and did not clear the significance bar;
- a self-supervised sequence model (and a pretrained variant) reached ~0.32–0.33 alone and, folded
  into the ensemble, improved the point estimate but with confidence intervals spanning zero;
- oversampling rare classes inside folds did not beat the calibrated ensemble;
- logistic stacking of edge scores underperformed a plain soft vote;
- a large expanded side-table feature set added only ~0.001 to a comparable model.

These negatives shaped the final, smaller, better-calibrated pipeline.

---

## Repository layout

```
.
├── README.md
├── pyproject.toml                 # pinned dependency set
├── uv.lock                        # locked resolution
├── src/                           # reserved for packaged production code
├── notebooks/                     # exploratory notebooks (not required to reproduce)
├── work/
│   ├── INDEX.md                   # authoritative artifact index
│   ├── scripts/                   # reproducible feature + modelling scripts
│   ├── reports/                   # per-study reports, metrics and raw logs
│   ├── features/                  # generated feature matrices (parquet, gitignored)
│   ├── docs/                       # modelling plan and conventions
│   ├── specs/                     # study specifications
│   └── audit/                     # leakage / point-in-time audit notes
└── outputs/                       # generated prediction artefacts (gitignored)
```

Raw data (AIS pings, labels, and the static maritime tables) lives at the repository root and is
**never committed**. It is read-only and must not be modified.

---

## Reproducibility

```bash
# create the pinned, repo-local environment
uv sync

# feature engineering (writes to work/features/, all read-only over raw data)
uv run work/scripts/fe1_featurize.py
uv run work/scripts/fe_group8.py
uv run work/scripts/side_tables.py

# modelling and calibration
uv run work/scripts/baseline_model.py
uv run work/scripts/conflearn.py
uv run work/scripts/catboost_ovr.py
uv run work/scripts/ensemble_consolidate.py
uv run work/scripts/section5_tune.py
```

All runs use a fixed seed for determinism; large feature matrices and prediction artefacts are
gitignored and regenerable from the scripts and reports. Each study's report records its inputs,
metrics and the exact commands used.

---

## Environment

Python 3.12, with pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1, polars 2.2.0,
duckdb 2.0.1, shapely 2.2.0, scikit-learn 1.9.1, lightgbm 4.7.0, xgboost 3.4.1, catboost 1.2.10,
optuna 5.1.0, and CPU PyTorch 2.15.0. Versions are pinned in `pyproject.toml` and locked in
`uv.lock`.

---

## Limitations and next steps

- **Domain shift** between the two seas is the dominant source of error; per-sea normalisation
  helps but does not remove it. Region-aware modelling or domain adaptation is the clearest next
  lever.
- **Pairwise coverage** is sparse: many ships have no encounter, so relational features help the
  classes that need them but cannot lift the macro average much on their own.
- **Rare classes** (identity swap, rescue, fuel transfer) remain data-limited; the specialist
  detector is a partial mitigation, not a solution.
- **Label noise** bounds what calibration can do; better cleaning or human-in-the-loop relabelling
  would likely outperform further model tuning.
- The learned sequence representation is promising but, at this data scale, not yet better than
  the calibrated tabular ensemble under nested CV.
