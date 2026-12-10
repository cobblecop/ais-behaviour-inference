# A2-FIX + repo structure — report

Task: `task_f651fbf9a32c` / dispatch `ctx_2486b34e2a29`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` created via `uv sync` (python 3.12.13) — see §5
Status: **succeeded**. No `train_labels.csv` opened. No label statistic computed. No
`*.parquet`/`*.csv` modified (md5 verified vs A1 baseline). No new model trained.

Related: `work/reports/A2_report.md` (corrected), `work/docs/DARKFLEET_PLAN_v2.md` (corrected),
`work/audit/E10_waivers.md`, `work/INDEX.md`.

---

## 1. Persistent in-repo layout (Part 1)

Created under the repo (nothing left depending on `/tmp`):

```
work/specs/    A1_spec, A1_wake, A2_spec, A2_wake, REVIEW_spec/wake,
               A2_REVIEW_spec/wake, A2_FIX_spec/wake, A2_FIX_REVIEW_spec
work/reports/  A1_env_report, A2_report (corrected), A2_FIX_report (this),
               a2_part1..6_output.txt (raw stdout)
work/scripts/  a2_part1_static, a2_part2_ts, a2_part3_quality, a2_part4_asof,
               a2_part5_shift, a2_part5b_adv, a2_part6_sectors_licences
work/logs/     uv_sync.log
work/docs/     DARKFLEET_PLAN_v2.md (authoritative, corrected), MANDATORY_SPEC_BLOCK.md
work/audit/    E10_waivers.md
src/           .gitkeep (future production code)
notebooks/     .gitkeep (future Kaggle notebook, PRIVATE)
outputs/       .gitkeep (gitignored except final submission.csv)
work/INDEX.md  authoritative index; /tmp/opencode copies marked STALE
```

All `/tmp/opencode/...` references inside migrated artifacts were rewritten to `work/...`
paths (19 files touched; residual mentions remain only in the A2-FIX spec text that *describes*
the migration). `work/INDEX.md` names the authoritative copy of every artifact and marks all
`/tmp/opencode/` copies as **stale / non-authoritative**. Nothing in `/tmp/opencode` was
deleted.

## 2. Corrections applied (Part 2)

### 2.1 Finding 1 — licence dialect buckets (corrected)
`work/reports/A2_report.md` Finding 1 now states the verified split reproduced by
`work/scripts/a2_part6_sectors_licences.py`:

| bucket | rows |
|---|---:|
| present verbatim in `sectors.csv` | **48,314** (91.23%) |
| `AS-{n}-{m}` dash dialect | 400 |
| `BB-{n}-{m}` dash dialect | 481 |
| AS out-of-grid (grid-format id) | 1,611 |
| BB out-of-grid (grid-format id) | 2,153 |
| **absent total** | **4,645 (8.77%)** |

The previous draft's "AS-dash 881" and "2,148 out-of-grid" were **wrong** and are struck.
The text now requires the A3 normaliser to handle **both** `AS-{n}-{m}` **and** `BB-{n}-{m}`
dash dialects, and to route genuinely out-of-grid ids to **`OUT_OF_GRID` = "unknown licence",
NOT "unlicensed"**.

### 2.2 Finding 2 — sector coverage (corrected)
"In-grid" is stated explicitly as **lat AND lon both inside a sector bounding box**
(inclusive). Per-split figures (no more blanket "~19%" blanket statement):

| split | pings | in-grid | in% | out% |
|---|---:|---:|---:|---:|
| train | 4,538,039 | 3,667,081 | 80.81% | **19.19%** |
| unlabelled | 3,171,783 | 2,656,480 | 83.75% | **16.25%** |
| test | 1,898,423 | 1,591,006 | 83.81% | **16.19%** |

### 2.3 Reproducible script
`work/scripts/a2_part6_sectors_licences.py` recomputes findings 1 and 2 from
`licences.csv` + `sectors.csv` + pings **lat/lon only**, with hard `assert`s on the expected
numbers. Raw output: `work/reports/a2_part6_output.txt`. It **does not read any label file**
(verified by grep: no `read_csv`/`read_parquet` on `train_labels`).

### 2.4 Plan v2 fixes
- Deleted the false "registry_history is de facto safe (all changes precede track start)"
  claim. Replaced with: *"`registry_history` is NOT de facto safe: A2 found **82 / 21 / 24**
  registry changes at or after track start in train / unlabelled / test, so E1's
  `date < track_start` filter is mandatory and the same-day boundary must be decided
  *(superseded by the strict 84/21/24 UTC rule — see `work/docs/MANDATORY_SPEC_BLOCK.md`)*
  explicitly."*
- Date ranges corrected to **train 2026-06-01..08-30, unlabelled 2026-09-29..11-29,
  test 2026-10-01..11-29** (UTC, from A2 §2).
- All `/tmp/opencode/...` path references rewritten to `work/...` (verified: zero `/tmp/`
  references left in `work/docs/DARKFLEET_PLAN_v2.md`).

### 2.5 E10 waiver (recorded in `work/audit/E10_waivers.md` + A2 report §7)
- The **label-free diagnostic LightGBM** (`a2_part5b_adv.py`, synthetic AS=0/BB=1 target, no
  competition label) is logged as a waiver. Its **12 ping-derived aggregates are
  DIAGNOSTIC-ONLY**; **A3/A4 may NOT import them as production features.**
- The `sample_submission.csv` format check is disclosed as format-only; **future format checks
  must use `usecols=['id']`** so the label column is never loaded.

### 2.6 A3 notes added (plan + INDEX)
- `registry_history.csv` has **5,624 null `old_value`/`new_value`** → use presence flags.
- `licences.gear` ∈ {`longline`,`purse_seine`,`trawl`} vs label class **`purse_seining`** →
  explicit gear↔label map required (no string equality).

## 3. Repo structure (Part 3)

- `.gitignore`: excludes `*.parquet`, `*.csv`, `.venv/`, `__pycache__/`, `.ipynb_checkpoints/`,
  `kaggle.json`, `.kaggle/`, `outputs/*` (re-includes `outputs/submission.csv` and
  `outputs/.gitkeep`). Verified with `git check-ignore`.
- `pyproject.toml`: pins the 13 verified packages (python 3.12). torch is sourced from the
  **PyTorch CPU index** (`explicit = true`) so resolution yields `torch 2.15.0+cpu` and does
  not pull CUDA wheels.
- `uv.lock`: generated (`uv lock`, 99,188 bytes / ~97 KiB) and re-locked after the CPU-torch source so the lock
  contains `torch 2.15.0+cpu` and **zero nvidia-* runtime packages** for the non-darwin marker
  (only xgboost's optional `nvidia-nccl-cu13` marker remains, an xgboost 3.4.1 upstream dep).
- `README.md`: layout, install/run commands, no-leakage rule summary, Kaggle-private-notebook
  requirement, phase status.
- `src/`, `notebooks/`, `outputs/` created with `.gitkeep`.

## 4. Environment / uv status

`uv sync` **succeeded** (`work/logs/uv_sync.log`, `EXIT=0`, "Installed 52 packages").
Repo-local `.venv` (2.2 GB) imports all 13 libraries:

```
pandas 3.1.2  pyarrow 26.0.1  torch 2.15.0+cpu  cuda False
```

`work/scripts/a2_part6_sectors_licences.py` runs under the repo-local venv and reproduces
19.19 / 16.25 / 16.19 exactly. **E4 goal met — no waiver needed for the venv.** (The *first*
`uv sync` attempt, before the CPU-torch source was added, began downloading ~2 GB of CUDA 13
wheels; it was aborted and the source pinned to CPU. See `work/logs/uv_sync.log` for the final,
successful run.)

## 5. Data integrity (A1 baseline preserved)

```
train_pings.parquet       92158e8ca63b833675ee09c5831e55fa   == A1
unlabelled_pings.parquet  324587a9e8ea364a7f683bcaf61a3b3a   == A1
test_pings.parquet        c984c15eca3a367dc93f348fa61ce5ba   == A1
```

No `*.parquet`/`*.csv` modified, moved, renamed or deleted. No data or credential file staged
in the commit (verified: `git diff --cached --name-only | grep -Ei '\.parquet|\.csv|kaggle'`
→ empty).

## 6. Git

Exactly **one** commit, containing only code/docs/specs/reports/scripts/pyproject/uv.lock/
.gitignore/README (+ the pre-existing PROBLEM_STATEMENT.md and starter_notebook.ipynb that ship
with the challenge). No raw data, no `kaggle.json`, no `.venv`.

`git status --short` after commit: **clean** (no untracked data leaking in; `git status` shows
nothing because every raw file is gitignored).

## 7. E1–E10 audit log (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | plan corrected | registry "de facto safe" claim removed; 82/21/24 post-start counts recorded *(superseded by strict 84/21/24 — see mandatory block)* |
| E2 nested cross-fitting | not exercised | no model |
| E3 pair-label discipline | n/a | no labels |
| E4 reproducibility | **DONE** | repo layout, `.gitignore`, `pyproject.toml`, `uv.lock`, repo-local `.venv` via `uv sync`, one commit |
| E5 Kaggle privacy | **HONOURED** | `.gitignore` blocks `kaggle.json`/`.kaggle/`; README documents PRIVATE notebook; token never handled |
| E6 sentinel masking | carried into plan | rates unchanged from A2 |
| E7 duplicate aggregation | carried into plan | 0.99% unchanged |
| E8 uniform/balanced weights | carried into plan | — |
| E9 no sample_submission/LB signal | **HONOURED** | see W2 waiver; `usecols=['id']` rule set |
| E10 audit log | **THIS TABLE + `work/audit/E10_waivers.md`** | — |

**Label access:** `train_labels.csv` never opened. Verified: `grep -rn "train_labels" work/scripts src/`
returns only a docstring comment in `a2_part6_sectors_licences.py`; no read call exists.

**Waivers:** only W1 (diagnostic adversarial model) and W2 (sample_submission format read), both
in `work/audit/E10_waivers.md`. No other deviations.

## 8. What is left (handoff)

- **A3** must: (a) define `OUT_OF_GRID` sector + licence-dialect normaliser covering **both**
  `AS-{n}-{m}` and `BB-{n}-{m}`; (b) map `purse_seine`→`purse_seining` explicitly; (c) use
  presence flags for the 5,624 null registry values; (d) build feature groups 1–5,7 under E1/E6/E7.
- **A4** encounter graph (group 6, E3).
- **A5** nested modelling + BB adaptation (sea-relative features; leave-one-region-out /
  temporal-holdout / adversarial pruning given AUC 0.93).
- **A6** ensemble + submission + format audit (`usecols=['id']` for the format check; exactly
  15,000 rows, `id,label`, exact 18 spellings).
- **A3/A4 must not import** the diagnostic aggregates listed in `work/audit/E10_waivers.md`.
