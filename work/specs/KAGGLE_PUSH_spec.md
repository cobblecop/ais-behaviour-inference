Task KAGGLE-PUSH — push the already-staged GROUP8 Kaggle kernel

Workspace: /home/noel/Hack4hack/Hack4Hack - ML Challenge 2

The local packaging is already done:
- work/kaggle/data/ contains the 9 provided data files + dataset-metadata.json
  (id noelsams/dark-fleet-group8-data); train_labels.csv and sample_submission.csv are NOT included.
- work/kaggle/group8_kernel.py (40 KB, smoke-tested) and work/kaggle/kernel-metadata.json exist
  (id noelsams/dark-fleet-group8, private, CPU, enable_internet true).
- .venv/bin/kaggle is Kaggle CLI 2.2.5.

Do ONLY the push/monitor steps; do not rebuild the pipeline or re-upload unless required.

TOKEN: read ~/.kaggle/access_token into KAGGLE_API_TOKEN in the shell. NEVER print/cat/echo/log it
and never write it into the repo. Example: export KAGGLE_API_TOKEN="$(cat ~/.kaggle/access_token)".

STEPS
1. Verify auth with a non-secret call. If it fails, report the exact non-secret error and stop.
2. Check the private dataset exists:
   .venv/bin/kaggle datasets list -m  (or `datasets files noelsams/dark-fleet-group8-data`).
   If missing, create it: .venv/bin/kaggle datasets create -p work/kaggle/data --dir-mode zip
   (private by default; do not pass --public). If it exists and the data is unchanged, do not
   re-upload. If create/version fails, report the exact error.
3. Push the kernel: .venv/bin/kaggle kernels push -p work/kaggle
   (if the kernel already exists, this pushes a new version; if CLI requires `kernels version`,
   use the appropriate command).
4. Poll status (a few times, not indefinitely):
   .venv/bin/kaggle kernels status noelsams/dark-fleet-group8
   until QUEUED/RUNNING/COMPLETE/ERROR. Report the status string.
5. If the push/status shows an error, report the exact non-secret error and the relevant Kaggle
   log location; do not retry more than twice.
6. Write work/reports/KAGGLE_PUSH_report.md with: dataset slug, kernel slug/URL, status at handoff,
   and the output download command (`kaggle kernels output noelsams/dark-fleet-group8 -p <dir>`).
   Commit only work/reports/KAGGLE_PUSH_report.md and work/specs/KAGGLE_PUSH_spec.md (do not commit
   work/kaggle/data, credentials, or other workers' files). Do not touch FE2/GROUP8 artifacts.
7. Finish with exactly one worker_done reporting the kernel slug/URL and status.

CONSTRAINTS: private dataset/kernel only; no token leakage; no external AIS; no labels uploaded.
