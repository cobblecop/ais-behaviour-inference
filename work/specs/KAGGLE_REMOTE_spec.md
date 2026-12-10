Task KAGGLE-REMOTE — run GROUP8 on Kaggle CPU, survive local shutdown

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2
Goal: package the provided data + the GROUP8 code into a PRIVATE Kaggle dataset and push a PRIVATE
CPU kernel that runs the label-free Group 8 pipeline remotely. The local machine will be shut
down; the kernel must continue on Kaggle and write outputs to /kaggle/working.

SECURITY / TOKEN (critical)
- The token is at ~/.kaggle/access_token (new Kaggle API token). NEVER print, cat, echo, log,
  copy into the repo, or include it in any notebook/kernel/output. Load it only into the shell
  environment for CLI calls, e.g. `export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)"`.
- If the installed CLI does not support KAGGLE_API_TOKEN, inspect `kaggle --version/--help` and
  use the supported credential mechanism without printing the secret. Do not commit kaggle.json.
- Keep the Kaggle dataset and kernel PRIVATE (is_private: true). Upload ONLY the provided data;
  no external AIS, no train_labels.csv, no sample_submission.csv.

STEP 1 — install Kaggle CLI
- Use uv: `uv pip install --python .venv/bin/python -U kaggle` (or `uv tool install kaggle`).
- Verify auth with a non-secret call (e.g. `kaggle datasets list -m` or `kaggle config view` piped
  to a 600-perm temp file and parse only the username; never print the token). If auth fails,
  report the exact non-secret error and stop.

STEP 2 — build the private dataset
- Create `work/kaggle/data/` (gitignored) containing ONLY:
  train_pings.parquet, unlabelled_pings.parquet, test_pings.parquet, vessels.csv,
  port_calls.csv, ports.csv, registry_history.csv, sectors.csv, protected_zones.csv.
  Do NOT include train_labels.csv or sample_submission.csv.
- Write `work/kaggle/data/dataset-metadata.json` with a title and an id
  `<username>/dark-fleet-group8-data` (obtain username from the create output; do not print the
  token). Use `kaggle datasets create -p work/kaggle/data --dir-mode zip` (private by default).
- Record the returned dataset slug/URL. If an existing dataset with the same slug exists, create
  a new version with `kaggle datasets version` instead of failing.

STEP 3 — write the kernel
- `work/kaggle/group8_kernel.py`: self-contained, label-free Group 8 pipeline reading
  `/kaggle/input/dark-fleet-group8-data/`. Requirements:
  * Build normalized per-track step sequences from pings for all 65k ships (dt, step distance,
    dsog, d_cog, heading-cog diff with sentinels masked, sog-current, receiver, rssi norm,
    dist_shore norm, depth norm, nav_status); dedup (ship_id,ts); deterministic sort and padding.
  * Train a small masked-ping reconstruction model (1D-CNN and/or BiGRU autoencoder) at
    SEED=20261210, CPU (torch deterministic), on all tracks; extract per-ship embeddings
    (16-32 dims) + reconstruction error summaries (mean/p95/max). Document the transductive-
    label-free caveat.
  * Auxiliary registry-type model: target `vessels.csv` `vessel_type` ONLY (no challenge labels);
    features from trajectory + draught + dims + port_calls as-of; output P(type) (7) and
    discrepancy vs recorded type. State registry type is noisy/auxiliary.
  * Shift audit: per-feature KS/PSI + seeded adversarial AS-vs-BB AUC; manifest
    KEEP/RELATIVISE/DROP; region-proxy handling.
  * Write to `/kaggle/working/`: fe_group8.parquet, fe_group8_manifest.csv,
    GROUP8_report.md, and any metrics CSVs. Print a concise summary (no secrets).
- `work/kaggle/kernel-metadata.json`: id `<username>/dark-fleet-group8`, title, code_file
  group8_kernel.py, language python, kernel_type script, is_private true, enable_internet true,
  dataset_sources [`<username>/dark-fleet-group8-data`], competition_sources [].
- Test the kernel script locally on a SMALL sample (e.g. 300-1000 ships) to catch syntax/shape
  errors before pushing; do not run the full job locally.

STEP 4 — push and confirm
- `kaggle kernels push -p work/kaggle`.
- Poll `kaggle kernels status <username>/dark-fleet-group8` until it is queued/running (not until
  completion). Report the kernel URL/slug, the dataset slug, and the exact command to download
  outputs later: `kaggle kernels output <slug> -p <dir>`.
- The local task may then finish; the kernel runs on Kaggle after shutdown.

STEP 5 — local artifacts
- Commit only: work/kaggle/group8_kernel.py, work/kaggle/kernel-metadata.json (no token),
  work/specs/KAGGLE_REMOTE_spec.md, and a short work/reports/KAGGLE_REMOTE_report.md with the
  slugs/URLs and status. Do NOT commit the staged data (~250 MB) or any credential.
- Do not touch FE2/GROUP8 local artifacts owned by other tasks except reading fe_group8.py.
- Two-run determinism is not required for the local packaging step; the Kaggle kernel itself must
  set deterministic seeds.

CONSTRAINTS
- No challenge labels (train_labels.csv is not uploaded); no test hand-labelling.
- No external AIS data; no public dataset/kernel; no token leakage.
- If Kaggle auth/quota/upload fails, report the exact non-secret error and stop; do not fake a run.

FINISH (exactly once): worker_done with the kernel slug/URL, dataset slug, status, and output
download command.
