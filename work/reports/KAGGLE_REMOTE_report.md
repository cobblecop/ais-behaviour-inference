# KAGGLE-REMOTE — GROUP8 on Kaggle CPU (private dataset + private kernel)

Status: kernel pushed and RUNNING on Kaggle; the local machine may be shut down.
All credentials stayed in the shell environment (`KAGGLE_API_TOKEN` read from
`~/.kaggle/access_token`); no token appears in this report, the kernel, the dataset or git.

## Slugs and URLs

| object | slug | URL |
|---|---|---|
| private dataset | `noelsams/dark-fleet-group8-data` | https://www.kaggle.com/datasets/noelsams/dark-fleet-group8-data |
| private kernel (v2) | `noelsams/dark-fleet-group8` | https://www.kaggle.com/code/noelsams/dark-fleet-group8 |

Both are private (`is_private: true`; `kaggle datasets create` creates private by default and
the pushed kernel metadata confirms `"is_private": true`). Internet is enabled only because the
kernel metadata requires it; the kernel makes no network calls and pulls no external data.

## Dataset contents (provided data only — 259 MB, 9 files)

`train_pings.parquet`, `unlabelled_pings.parquet`, `test_pings.parquet`, `vessels.csv`,
`port_calls.csv`, `ports.csv`, `registry_history.csv`, `sectors.csv`, `protected_zones.csv`.

Deliberately absent: the challenge label file and the placeholder submission file. No external
AIS data, no public dataset.

## Kernel

`work/kaggle/group8_kernel.py` — self-contained, label-free Group 8 pipeline run from
`/kaggle/input/dark-fleet-group8-data/` to `/kaggle/working/`:

1. duckdb step sequences for all 65k ships (E6 sentinels masked, E7 (ship_id, ts) dedup),
   11 channels × L=64 with deterministic uniform-stride truncation and padding mask.
2. Masked-ping reconstruction AE (Conv1d → BiGRU → 24-d bottleneck → BiGRU decoder), SEED=20261210,
   CPU, `torch.use_deterministic_algorithms(True)`, fixed batch order, 15 epochs.
3. Auxiliary registry-type model (target `vessels.csv:vessel_type` only; LightGBM with a
   deterministic sklearn fallback), 5-fold OOF, P(type) ×7 + `type_discrepancy`.
4. Shift audit: per-feature KS/PSI + seeded 5-fold adversarial AS-vs-BB AUC → KEEP/RELATIVISE/DROP.

Outputs written on Kaggle: `fe_group8.parquet`, `fe_group8_manifest.csv`,
`group8_shift_metrics.csv`, `group8_metrics.csv`, `group8_output.txt`, `GROUP8_report.md`.

CPU was kept (no GPU) deliberately: the model is ~135k parameters over 65k short sequences and
trains in minutes on CPU, so a GPU would add quota risk without changing the result. To use one
later, set `"enable_gpu": true` in `work/kaggle/kernel-metadata.json` and re-push.

## Getting the outputs after shutdown

```sh
export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"
kaggle kernels output noelsams/dark-fleet-group8 -p work/kaggle/out
```

## Run history

- **v1** — ERROR: the dataset mount was empty (`No files found that match the pattern
  "/kaggle/input/dark-fleet-group8-data/train_pings.parquet"`), almost certainly because the
  dataset had only just finished processing at push time.
- **v2** — input resolution made robust (`resolve_input_dir()` prints the `/kaggle/input`
  listing and globs for `train_pings.parquet`), pushed once the dataset reported `ready`.
  Status at hand-off: RUNNING (past dataset load; training step).

## Local validation

`GROUP8_INPUT=work/kaggle/data GROUP8_OUT=work/kaggle/local_smoke GROUP8_SMOKE_PER_SPLIT=150
GROUP8_SMOKE_EPOCHS=1 .venv/bin/python work/kaggle/group8_kernel.py` — all self-checks PASS,
35 feature columns produced. A 300-ship × 2-epoch dry run also passed with an adversarial
AS-vs-BB AUC of 0.828 ± 0.021 (smoke-scale, indicative only). The full 65k run happens only on
Kaggle, as required.
