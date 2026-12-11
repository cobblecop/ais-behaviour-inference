# SEQ — supervised AIS step-sequence model (Kaggle GPU kernel)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210`
**Status:** **kernel `noelsams/dark-fleet-seq` COMPLETE (version 3)** — the sequence model reaches
C1 OOF macro-F1 **0.3205** / top-1 0.4192, and its nested ensemble-add (0.3841) closes on but does
not beat the live Section 5 0.3844, so it was **not adopted**. The fetch/evaluation is in
`work/reports/SEQ_MERGE_report.md`. No credentials, large data, or test labels are committed.

---

## Kaggle assets (both private)

| asset | slug | content |
|---|---|---|
| data (reused) | `noelsams/dark-fleet-group8-data` | pings (`train/test/unlabelled_pings.parquet`), vessels, ports, port calls, registry, sectors, protected zones — no labels |
| labels (new) | `noelsams/dark-fleet-seq-labels` | **only** `train_labels.csv`, `c1_folds_primary.csv`, `conflearn_cleaned_labels.csv` (derived TRAIN artifacts) |
| kernel | `noelsams/dark-fleet-seq` | script kernel, GPU on, private, internet off, `dataset_sources` = both above |

- Kernel URL: https://www.kaggle.com/code/noelsams/dark-fleet-seq
- Dataset URL: https://www.kaggle.com/datasets/noelsams/dark-fleet-seq-labels
- Push history: v1 **ERROR** (labels dataset not yet mounted at `/kaggle/input/datasets/...`),
  v2 **ERROR** (`NameError: patience` in the early-stop branch; path resolution fixed), **v3
  COMPLETE** — run ≈ 142 s on `cuda`, best epochs `[9, 12, 12, 13, 12]`.

## Model

Per-ship **step sequences** from raw pings (deduped on `(ship_id, ts)`, sentinel-aware):

| feature | transform |
|---|---|
| `dt` | clip 0–6 h / 6 h |
| step distance | haversine, clip 0–50 km / 50 |
| `Δsog` | \|Δ\| clip 0–10 / 10 |
| `Δcog` | circular diff / 180 |
| heading−COG diff | heading 511 masked → 0 / 180 |
| `sog − current_speed` | clip −1..1 |
| receiver code | factorised / 8 |
| `rssi` | (rssi+110)/30 clip 0–2 |
| `dist_shore` | /500 clip 0–1 |
| `depth` | log1p /10 clip 0–1 |
| `nav_status` | /15 |

Up to **L = 64** evenly spaced steps per ship (deterministic `linspace`), zero-padded with an
explicit mask. No label enters the inputs.

**Architecture:** `Conv1d(11→96, k=5) → BN → ReLU → Conv1d(96→96, k=3) → BN → ReLU →
BiGRU(96, 2×96) → additive attention pooling (masked) → MLP(192→128→18)`, dropout 0.3.
Weighted cross-entropy with class-balanced weights × CONFLEARN `soft_conflict` sample weights
(TRAIN rows only). AdamW (lr 1e-3, wd 1e-4), grad clip 3.0, batch 256.

**Protocol (E2):** 5 C1 outer folds; for outer fold *k* the inner validation fold is the next
C1 fold (never the outer fold); early stopping (patience 3, max 20 epochs) selects the best inner
macro-F1 checkpoint; the outer fold is only predicted. Test probabilities come from a full-train
fit at the median best epoch (no early stopping on test).

**Determinism:** `torch.manual_seed(20261210)`, `numpy` seed, `cudnn.deterministic=True`,
`cudnn.benchmark=False`, `torch.use_deterministic_algorithms(True, warn_only=True)`, fixed
epochs/batches. GPU reduction order can still differ at the last bits (documented in the kernel
config); two remote runs are not required by the spec.

## Kernel outputs (written to `/kaggle/working`)

- `seq_oof_probs.parquet` — 25,000×22 (`ship_id, fold, y, pred, p_*`), C1 OOF
- `seq_test_probs.parquet` — 15,000×20 (`ship_id, pred, p_*`), full-train fit
- `seq_metrics.csv` (OOF macro-F1/top-1 + 0.3791 reference), `seq_per_class.csv`,
  `seq_fold_metrics.csv`, `SEQ_report.md`, `seq_config.json`

**Download command (follow-up task):**
```
uv run kaggle kernels output noelsams/dark-fleet-seq -p work/kaggle/seq-out
```
The follow-up must evaluate a nested ensemble-add of these probabilities against **0.3791** /
**0.3844** with a paired-bootstrap CI, and only touch `outputs/submission.csv` if CI-supported.

## Local smoke test (done)

`SEQ_SMOKE=1` on CPU with 929 train ships (35 identity_swap positives), 300 test, L=16, 2 folds,
2 epochs: OOF macro-F1 **0.1034**, top-1 0.3147 on the 394 covered rows. This validates the
sequence builder, fold loop, early-stop plumbing, full-train fit, and all artifact writers —
**it is not a performance estimate** (tiny subset, 2 epochs). Artifacts were written to a temp
dir; nothing from the smoke run is committed.

## Caveats

- Different representation (raw step sequences), so usefulness depends on a future nested
  ensemble-add beating 0.3844 with a CI excluding 0; no such claim is made here.
- The kernel image must have `torch` preinstalled (Kaggle GPU images do); `enable_internet=false`.
- Sequence builder loops per ship in Python (65k ships) — a few minutes on the Kaggle CPU before
  training; `L=64` caps memory.
- Class balance is extreme (78 identity_swap); the weighted loss and per-fold macro-F1 reporting
  are the honest view, not accuracy.

## E1–E10 audit (SEQ packaging scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | sequences use only the ship's own ordered pings; no side tables/backfill |
| E2 nested cross-fitting | **PASS** | outer C1 folds; inner-fold early stopping only; full-train fit for test; no outer-fold labels in training |
| E3 pair-label discipline | **N/A** | no pair features; partner labels never used |
| E4 reproducibility | **PASS** | script + metadata + report committed; env pinned; stray `-l` ignored; kernel source mirrored in `work/kaggle/seq/` |
| E5 Kaggle privacy | **PASS** | both datasets and the kernel are **private**; only provided/derived data; no external AIS; token used only as a shell env var, never printed/copied/logged/committed |
| E6 mask sentinels | **PASS** | heading 511 masked before the heading−COG diff |
| E7 duplicate aggregates | **PASS** | `drop_duplicates(["ship_id","ts"])` before sequence steps |
| E8 balanced weights | **PASS** | class-balanced × `soft_conflict` weights for TRAIN only; no prior/smoothing |
| E9 no sample_submission/leaderboard | **PASS** | never read; no leaderboard; test sequences unlabelled |
| E10 audit + waivers | **PASS** | this section; W-SEQ-1 |

**Waiver W-SEQ-1 (E5/E10):** no token is embedded anywhere in the repo or kernel; the Kaggle API
token was supplied only via `KAGGLE_API_TOKEN` in the shell. The labels dataset contains only
derived TRAIN artifacts (labels/folds/cleaned weights), no raw pings and no test labels.

## Deliverables

| path | content |
|---|---|
| `work/scripts/seq_model_kernel.py` | training script (canonical) |
| `work/kaggle/seq/kernel-metadata.json` | private GPU script-kernel metadata |
| `work/kaggle/seq/seq_model_kernel.py` | synced copy used by `kaggle kernels push` |
| `work/kaggle/seq-labels/dataset-metadata.json` | private labels-dataset metadata |
| `work/reports/SEQ_report.md` | this report |

The labels CSVs in `work/kaggle/seq-labels/` are gitignored (`*.csv`) and are not committed.