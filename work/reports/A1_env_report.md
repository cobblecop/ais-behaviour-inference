# A1 — Tooling Setup Report

Task: `task_3934a4781b81` / dispatch `ctx_56299d2efb82`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Python env: `/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv` (Python 3.12.13)
Status: **succeeded** — all five packages installed, imports verified, parquet metadata read. No data files touched.

---

## 1. Install command (exact)

```bash
cd "/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
/home/linuxbrew/.linuxbrew/bin/uv pip install \
  --python "/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" \
  pyarrow polars duckdb shapely optuna
```

### Output (verbatim, tail)

```
Using Python 3.12.13 environment at: /home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv
Resolved 16 packages in 763ms
Downloading pyarrow (52.5MiB)
Downloading duckdb (23.8MiB)
Downloading shapely (2.2MiB)
Downloading sqlalchemy (4.5MiB)
Downloading polars-runtime-32 (49.7MiB)
 Downloaded shapely
 Downloaded sqlalchemy
 Downloaded duckdb
 Downloaded polars-runtime-32
 Downloaded pyarrow
Prepared 10 packages in 33.21s
Installed 10 packages in 168ms
 + alembic==1.20.1
 + colorlog==6.12.0
 + duckdb==2.0.1
 + mako==1.4.3
 + optuna==5.1.0
 + polars==2.2.0
 + polars-runtime-32==2.2.0
 + pyarrow==26.0.1
 + shapely==2.2.0
 + sqlalchemy==2.1.10
```

Note: `alembic`, `colorlog`, `mako`, `sqlalchemy` came in as transitive deps of `optuna`.
Install exited 0; no errors.

## 2. Import + version verification

```bash
"/home/noel/Hack4hack/Hack4Hack - ML Challenge/.venv/bin/python" -c "
import pyarrow, polars, duckdb, shapely, optuna, pandas, lightgbm, xgboost, catboost, sklearn
..."
```

```
python     3.12.13
pyarrow    26.0.1
polars     2.2.0
duckdb     2.0.1
shapely    2.2.0
optuna     5.1.0
pandas     3.1.2
numpy      2.5.5
scipy      1.18.1
torch      2.15.0+cpu  (torch.cuda.is_available() -> False)
lightgbm   4.7.0
xgboost    3.4.1
catboost   1.2.10
sklearn    1.9.1
```

All imports succeed. The five previously-missing packages are now present. Note `numpy`
reports **2.5.5**, not the 2.5.1 stated in the task brief — minor drift in the shared venv,
harmless for these packages. `torch` is CPU-only (`2.15.0+cpu`, CUDA unavailable), so no GPU
path exists; use `n_jobs`/`num_threads` for parallelism.

## 3. Parquet metadata only (no scan, no read_parquet)

Method: `pyarrow.parquet.ParquetFile(f)` → `.metadata` / `.schema_arrow`. Metadata read only; no row data, no column data loaded.

| file | num_rows | num_row_groups | num_columns | size on disk |
|---|---:|---:|---:|---:|
| train_pings.parquet | 4,538,039 | 10 | 25 | 123,135,152 B (~117 MiB) |
| unlabelled_pings.parquet | 3,171,783 | 7 | 25 | 86,125,583 B (~82 MiB) |
| test_pings.parquet | 1,898,423 | 4 | 25 | 51,423,431 B (~49 MiB) |

Total ping rows across the three files: **9,608,245**.

Row-group layout (rows, bytes) — all files use ~500k-row groups:

```
train_pings.parquet      num_rows 4538039 num_row_groups 10
  [(500000,19255475),(500000,19269530),(500000,19266696),(500000,19240773),(500000,19299685),
   (500000,19293928),(500000,19306922),(500000,19284685),(500000,19302731),(38039,1720356)]
unlabelled_pings.parquet num_rows 3171783 num_row_groups 7
  [(500000,19396976),(500000,19383144),(500000,19380868),(500000,19356490),(500000,19320000),
   (500000,19340029),(171783,7121222)]
test_pings.parquet       num_rows 1898423 num_row_groups 4
  [(500000,19395065),(500000,19357989),(500000,19368621),(398423,15549468)]
```

### Schema — identical for all three ping files

`created_by: parquet-cpp-arrow version 26.0.1`

```
ship_id:        large_string
ts:             int64
lat:            double
lon:            double
sog:            double
cog:            double
heading:        int16
rot:            int16
nav_status:     int8
draught:        double
msg_type:       int8
receiver:       large_string
rssi:           double
ais_class:      large_string
dim_bow:        double
dim_stern:      double
destination:    large_string
wind_speed:     double
wave_height:    double
current_speed:  double
current_dir:    double
depth_m:        double
dist_shore_km:  double
is_night:       int8
firmware:       large_string
-- schema metadata --
pandas: '{"index_columns": [], "column_indexes": [], "columns": [{"name":' + 2933
```

25 columns, same order and dtypes in all three files. So train / unlabelled / test are
column-compatible and share one feature schema. Extra context columns already present:
environment (`wind_speed`, `wave_height`, `current_speed`, `current_dir`, `depth_m`,
`dist_shore_km`, `is_night`), vessel dims (`dim_bow`, `dim_stern`), and telemetry
(`rssi`, `receiver`, `msg_type`, `firmware`, `ais_class`, `destination`).

## 4. `git status --short` (workspace)

```bash
cd "/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
git status --short
```

```
?? -l
?? PROBLEM_STATEMENT.md
?? licences.csv
?? port_calls.csv
?? ports.csv
?? protected_zones.csv
?? registry_history.csv
?? sample_submission.csv
?? sectors.csv
?? starter_notebook.ipynb
?? test_pings.parquet
?? train_labels.csv
?? train_pings.parquet
?? unlabelled_pings.parquet
?? vessels.csv
```

Branch `master` exists but has **no commits yet** (`fatal: your current branch 'master' does not have any commits yet`), so everything shows as untracked.

Observation: there is a stray file literally named `-l` in the workspace (almost certainly
created by a mis-quoted `ls -l > -l` / bad redirect). It is untracked and left untouched.

## 5. Read-only / integrity confirmation

All data files still carry their original dataset timestamps (`2026-12-09 20:26`–`20:27`),
and only read-only operations (`ParquetFile(...).metadata`, `ls`, `md5sum`) were issued
against them. `ls -l` (size + mtime):

```
-rw-r--r-- 1 noel noel  51423431 2026-12-09 20:27 test_pings.parquet
-rw-r--r-- 1 noel noel    556666 2026-12-09 20:27 train_labels.csv
-rw-r--r-- 1 noel noel 123135152 2026-12-09 20:26 train_pings.parquet
-rw-r--r-- 1 noel noel  86125583 2026-12-09 20:27 unlabelled_pings.parquet
```

`md5sum` baseline (for later tasks to compare against; `train_labels.csv` intentionally
omitted so no label file is ever touched):

```
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
cd9cf3b4113225ebc61e6aa7124b92b3  licences.csv
006ddf2dc2058092f32a68430ad916ce  port_calls.csv
33c88ca114af4fad69afb310dca334e5  ports.csv
6301dfaba6d833543e25dfb4022b086b  protected_zones.csv
ac9b203f4ea5c2a6aa6730b24f668e93  registry_history.csv
9885ef9bd743bf025251df733fa8e274  sample_submission.csv
11171f9f6237756c8b5b597f337c22cc  sectors.csv
6c28775d952e7e05397a6e77dc2d0978  vessels.csv
```

No `*.parquet` or `*.csv` was modified, moved, renamed or deleted. `train_labels.csv` was
**not opened** — no label contents read, no label statistics computed, no labels joined to
anything. Only this report file was written.

## 6. What is left (for downstream tasks)

- Environment is ready for `pyarrow` / `polars` / `duckdb` based loading, `shapely` geo ops
  (protected zones, port geometry), and `optuna` tuning.
- Not done here by design: any feature engineering, model code, notebooks, submission files.
- Suggested next step for A2: confirm join keys (`ship_id`) and timestamp units on `ts`
  (int64, epoch unit not yet verified — needs a targeted read of a few columns), plus the
  shapes/schemas of the static CSVs (`vessels`, `ports`, `port_calls`, `sectors`,
  `protected_zones`, `registry_history`, `licences`) before any feature work.
