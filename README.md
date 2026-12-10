# Dark Fleet — AIS ML Challenge 2

Leakage-safe classification of AIS vessel tracks into 18 behavioural classes (dark-vessel /
"Dark Fleet" detection). **No model, feature or submission code exists yet** — this repo is
currently at the end of the EDA / foundation phase (A1, A2, A2-FIX).

Authoritative plan: [`work/docs/DARKFLEET_PLAN_v2.md`](work/docs/DARKFLEET_PLAN_v2.md).
Non-negotiable rules: [`work/docs/MANDATORY_SPEC_BLOCK.md`](work/docs/MANDATORY_SPEC_BLOCK.md).
Artifact index: [`work/INDEX.md`](work/INDEX.md).

---

## Layout

```
.
├── README.md                     <- this file
├── pyproject.toml                <- pinned dependency set
├── uv.lock                       <- locked resolution (reproducibility source)
├── .gitignore                    <- raw data, .venv, kaggle.json excluded
│
├── work/                         <- all durable, in-repo working artifacts
│   ├── INDEX.md                  <- authoritative copy of every artifact
│   ├── specs/                    <- task specs + wake messages (A1, A2, A2-FIX, reviews)
│   ├── reports/                  <- reports + verbatim script output
│   │   ├── A1_env_report.md      <- env + md5 baseline of the data
│   │   ├── A2_report.md          <- EDA (corrected in A2-FIX)
│   │   ├── A2_FIX_report.md      <- this phase's report
│   │   └── a2_part*_output.txt   <- raw stdout of each audit script
│   ├── scripts/                  <- reproducible, read-only analysis scripts
│   ├── logs/                     <- command logs
│   ├── docs/                     <- plan v2 + mandatory spec block
│   └── audit/                    <- E10_waivers.md (E1–E10 audit log)
│
├── src/                          <- production code (future: features, models)
├── notebooks/                    <- Kaggle notebook (future, must stay PRIVATE)
└── outputs/                      <- submissions/model artifacts (gitignored except submission.csv)
│
└── <raw data>                    <- *.parquet / *.csv at repo root, GITIGNORED, READ-ONLY
```

Raw data files (`train_pings.parquet`, `unlabelled_pings.parquet`, `test_pings.parquet`,
`train_labels.csv`, `vessels.csv`, `licences.csv`, `port_calls.csv`, `ports.csv`,
`protected_zones.csv`, `registry_history.csv`, `sectors.csv`, `sample_submission.csv`) sit at
the repo root and are **never committed**. Do not modify, move, rename or delete them.

---

## Install / run

The pinned dependency set is in `pyproject.toml`; `uv.lock` is the reproducibility source.
The repo-local `.venv` is created by `uv sync` — see `work/reports/A2_FIX_report.md` §4
(E4 goal met: repo-local .venv + uv.lock).

```bash
# Option A — create a repo-local venv (recommended, E4 goal)
uv sync

# Option B — reuse the existing sibling venv (fallback for speed only)
/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python <script>
```

Run an analysis script (all are read-only over the raw data):

```bash
uv run work/scripts/a2_part6_sectors_licences.py
uv run work/scripts/check_utc_date_boundary.py
uv run work/scripts/b1_ping_quality.py
# or, with the sibling venv:
"/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" \
    work/scripts/a2_part6_sectors_licences.py
```

Verified versions: python 3.12, pandas 3.1.2, numpy 2.5.5, scipy 1.18.1, pyarrow 26.0.1,
polars 2.2.0, duckdb 2.0.1, shapely 2.2.0, optuna 5.1.0, lightgbm 4.7.0, xgboost 3.4.1,
catboost 1.2.10, scikit-learn 1.9.1, torch 2.15.0+cpu (no local GPU).

---

## No-leakage rules (summary — full text in the mandatory block)

- **E1 As-of joins.** No post-ping / post-track side-table value may be used. `port_calls`
  filtered to `departure < track_start` (never overlapping the track); `licences` require
  `valid_from ≤ ping_date ≤ valid_to` **plus** sector+gear match **at each ping**;
  `registry_history` requires **`date < date(track_start)` in UTC (strict)** —
  `CAST(date AS DATE) < CAST(to_timestamp(track_start_ts) AT TIME ZONE 'UTC' AS DATE)`, which
  excludes **84/21/24** rows in train/unlabelled/test (loose `date < track_start` would exclude
  only 82/21/24); `destination` as-of each ping, never backfilled.
- **E2 Nested cross-fitting.** Outer StratifiedGroupKFold; inner K−1 folds fit *every*
  label-derived artifact (cleaner, noise matrix, weights, OOF meta-features, z-scores,
  thresholds/multipliers, priors). A row's own fold never predicts that row.
- **E3 Pair-label discipline.** Partners contribute pings/registry only, **never** their labels.
- **E6** mask sentinels `heading=511`, `rot=-128`, `nav_status=15` before kinematics.
- **E7** aggregate `(ship_id, ts)` duplicates (~0.99%).
- **E8** uniform/balanced weights + per-class thresholds; no empirical-prior weighting.
- **E9** never use `sample_submission.csv` labels or leaderboard feedback as signal.
- **E10** record an E1–E10 audit; deviations need a written waiver
  ([`work/audit/E10_waivers.md`](work/audit/E10_waivers.md)).

**`train_labels.csv` must never be opened** outside an approved modelling task that explicitly
scopes label use.

## Kaggle requirement (E5)

- The Kaggle **dataset and notebook must be PRIVATE**.
- Upload **only** the provided data. No external AIS data. No AIS-pretrained weights
  (generic pretrained libraries/models are fine).
- The notebook is part of the top-5 write-up.
- **The Kaggle token is never stored in chat, repo, logs or specs.** `kaggle.json` / `.kaggle/`
  are gitignored.

## Status

| phase | state |
|---|---|
| A1 env + data integrity | done |
| A2 EDA (ts unit, sentinels, duplicates, E1 violations, domain shift) | done, corrected |
| A2-FIX repo structure + corrections | done |
| A3 features (groups 1–5,7) | **not started** |
| A4 encounter graph (group 6, E3) | not started |
| A5 nested modelling + BB adaptation | not started |
| A6 ensemble + submission + format audit | not started |
