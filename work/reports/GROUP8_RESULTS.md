# GROUP8 — results of the completed Kaggle run (GROUP8-FETCH)

Run fetched: private kernel `noelsams/dark-fleet-group8`, status **COMPLETE**, run tag
`full-65k`. Downloaded 2026-12-11 into `work/kaggle/out/`. Outputs were produced 2026-12-10
19:53 UTC. Authoritative fetch report: this file. Kernel-side narrative copied verbatim to
`work/reports/GROUP8_report.md`.

## Label-free statement

The kernel trains on the provided ping files and side tables only. It never opens a challenge
label file, never reads the placeholder submission (E9), and never touches the leaderboard or
external AIS data (E5). **No `train_labels.csv` and no challenge labels are used anywhere in
this block.** The only supervised target in the whole run is the registry `vessel_type` in
`vessels.csv` (7 classes), which is auxiliary, noisy, self-reported metadata — not the
challenge label. The block therefore creates no label-derived artifact. Self-scan of the
kernel for forbidden tokens (label file / placeholder submission) reported CLEAN, and the
`group8_output.txt` header repeats the statement.

## Downloaded files

| file | size | role |
|---|---|---|
| `fe_group8.parquet` | 14.3 MB | 65,000 × 38 per-ship feature block (kept in `work/kaggle/out/`, **not committed**) |
| `fe_group8_manifest.csv` | 4.9 KB | 35 rows, `feature, group, decision, source, ks, psi, auc_alone, note` |
| `group8_shift_metrics.csv` | 4.9 KB | per-feature KS / PSI / single-feature AUC (same numbers as the manifest columns, verified identical) |
| `group8_metrics.csv` | 253 B | headline metrics |
| `GROUP8_report.md` | 4.3 KB | kernel-generated report |
| `group8_output.txt` | 6.8 KB | full stdout log (all self-checks PASS) |
| `dark-fleet-group8.log` | 15 KB | Kaggle JSON run log (left in `out/`, not committed) |

## Feature block shape

- `fe_group8.parquet`: **65,000 rows × 38 columns** = `ship_id` (str), `split` (str),
  `domain` (str) + **35 float32 features**. No NaN, no inf, no duplicate `ship_id`, no
  constant column.
- Split/domain counts: train/AS 25,000 · unlabelled/BB 25,000 · test/BB 15,000. The two
  label-like key columns are perfectly collinear (`train`⇔`AS`, `unlabelled`/`test`⇔`BB`) —
  they are keys, **not features**, and the manifest correctly omits them.
- Composition of the 35 features:

| group | count | what |
|---|---|---|
| `8a-embedding` | 24 | masked-ping autoencoder bottleneck (`emb_00`…`emb_23`) |
| `8b-reconstruction` | 3 | per-ship reconstruction error mean / p95 / max |
| `8c-registry-type` | 7 | OOF probabilities for the 7 registry types (`ptype_*`) |
| `8c-registry-type` | 1 | `type_discrepancy` = 1 − P(recorded registry type) |

- Embedding range ≈ [−5.55, 4.66]; `recon_err_max` reaches 15.18.
- Downloaded parquet MD5 **`fdcb39eed550914fa78d4b67cab8291b`**, identical to the MD5 the
  kernel logged at write time — the fetched artifact is byte-consistent with the run.

## Architecture and training

- Input sequences: 11 channels × L=64 steps, uniform-stride truncation of long tracks,
  zero-pad + mask. Channels are differenced/derived quantities (dt, step_km, dsog, dcog,
  hdg−cog, sog−current, receiver_t, rssi, log_dshore, log_depth, nav_status) after E6
  sentinel masking (heading 511 / rot −128 / nav_status 15) and E7 de-duplication on
  `(ship_id, ts)`.
- Model: Conv1d(11→48→48→64) → BiGRU(64) → Linear(128→24) bottleneck → BiGRU decoder →
  1×1-conv head; **135,635 params**.
- Objective: self-supervised masked-ping reconstruction, mask ratio 0.15, masked-MSE
  **1.2507 → 1.202479** over 15 epochs (508 batches/epoch), AdamW 2e-3, batch 128, CPU,
  torch threads=4, deterministic algorithms, SEED=20261210.
- Data volume: after de-duplication 4,493,108 train pings / 25,000 ships, 3,140,379
  unlabelled pings / 25,000 ships, 1,879,627 test pings / 15,000 ships; 4,025,420 valid
  steps fed to the model; 23,453 / 20,951 / 12,642 tracks truncated; every ship keeps ≥ 8
  valid steps (mean ≈ 63 of 64).
- Normalisation: robust global quantiles (median/IQR) fitted over the sequence steps; 0.8 %
  missing values filled to the median. **These quantiles are global (all three splits).**

## Auxiliary registry-type model

- Target `vessels.csv:vessel_type` (7 classes; recorded distribution fishing 26,837,
  cargo 14,703, tanker 13,253, research 6,319, reefer 2,202, bunker 1,059, tug 627).
- 40 features: trajectory/draught/dimension aggregates plus port-call aggregates joined
  **as-of** (`port_calls` 97,461 rows → 84,665 kept with `departure < track_start`).
- 5-fold OOF accuracy **0.8902** (folds 0.8908 / 0.8872 / 0.8931 / 0.8947 / 0.8855,
  n_val 13,000 each); mean P(recorded) **0.8499**; `type_discrepancy` = 1 − P(recorded).
- LightGBM if available (deterministic params), otherwise a seeded HistGradientBoosting
  fallback — the run log does not name which branch executed.

## Shift audit (AS vs BB)

- Seeded 5-fold adversarial AUC over the 35-dimensional learned block:
  **0.9619 ± 0.0017** (folds 0.9604 / 0.9605 / 0.9606 / 0.9645 / 0.9635).
- Manifest decisions: **KEEP 23 · RELATIVISE 12 · DROP 0** (23 = 16 embeddings + 7 `ptype`;
  12 = 8 embeddings + 3 reconstruction errors + `ptype_fishing`).
- Decision rule (documented in the kernel): DROP if `auc_alone ≥ 0.95 and ks ≥ 0.50`;
  KEEP if `ks < 0.15 and auc_alone < 0.70`; otherwise RELATIVISE. `auc_alone` is stored
  **orientation-free** as max(AUC, 1−AUC).
- Most region-like features (all RELATIVISE):

| feature | KS | PSI | auc_alone |
|---|---|---|---|
| `emb_04` | 0.309 | 0.588 | 0.696 |
| `emb_05` | 0.208 | 0.254 | 0.637 |
| `emb_10` | 0.246 | 0.788 | 0.634 |
| `emb_15` | 0.190 | 0.268 | 0.634 |
| `emb_01` | 0.195 | 0.307 | 0.633 |

- All three reconstruction errors are RELATIVISE with very large PSI (1.43 / 1.66 / 0.52)
  and `auc_alone` 0.58–0.63 — the AS/BB error distributions differ sharply even though the
  mean error is similar (AS 1.176 vs BB 1.285).
- Re-verified locally against the parquet: `emb_04` KS 0.3094 / AUC 0.6957, `emb_10` raw
  AUC 0.3658 → stored 0.6342, `recon_err_mean` raw AUC 0.3792 → stored 0.6208,
  `type_discrepancy` KS 0.0247 — the manifest numbers reproduce.

## Determinism evidence

- SEED=20261210 throughout; torch deterministic algorithms and fixed batch order; LightGBM
  `deterministic=True, force_row_wise=True`; input MD5 audit reports
  "input MD5s all match the A1 baseline: True" (mismatch reported, missing file aborts).
- The shipped artefacts carry their own hashes: parquet MD5 matches the fetched copy.
- All nine kernel self-checks PASS (unique ids, 65,000 ships, 25k/25k/15k split counts,
  finite normalised tensor, ≥ 8 valid steps per ship, finite embeddings/errors, `ptype`
  rows sum to 1, no NaN, manifest covers every feature column).
- Caveat: the run publishes no second-run byte comparison, so "deterministic" here rests on
  the seed/flag declarations, the input-MD5 audit and the self-checks — not on an
  independent rerun diff.

## Flags and things to watch

1. **The learned block is almost fully domain-separable** (adversarial AUC 0.962). No single
   dimension gets close (best `emb_04` 0.696), so the AS/BB signal is **multivariate** and
   spread through the representation. Any downstream label model using this block must be
   evaluated on the C1 OOD folds and must treat embeddings as region-carrying, not neutral.
2. **Transductive by design** (disclosed in the kernel report): the encoder is trained on all
   65k tracks including test, the normalisation quantiles are global, and `ptype` for ships
   absent from `vessels.csv` is predicted from a model fitted on all registered ships. This
   is label-free but means test-domain geometry informs the representation, so CV that
   reuses the embeddings can be mildly optimistic and the block is not a clean inductive
   feature set.
3. **DROP = 0, so no region proxy was removed.** The report's sentence "near-pure region
   proxies are DROPped in production" describes the policy, not this run: nothing crossed the
   DROP gate (`auc_alone ≥ 0.95`). `emb_04` (KS 0.309 / PSI 0.588 / AUC 0.696) is the
   closest thing to a sea proxy and ships as RELATIVISE, as do all reconstruction errors.
   Downstream use must actually honour RELATIVISE (per-sea/fold relativisation), otherwise
   the block re-introduces exactly the AS↔BB shortcut C2 documented.
4. **No feature names region or sea**, but embedding dimensions can encode it; the manifest
   flags them, and there is no direct `sea`/`region`/`sector` column to strip.
5. `split` and `domain` travel inside the parquet and are perfectly collinear. They must be
   dropped before modelling; a naive `select_dtypes`/`dropna` consumer could otherwise feed
   an AS/BB label into a model.
6. **`type_discrepancy` is heavy-tailed and conflates two effects.** It is 1 − p(recorded
   class) from the OOF registry model: mean 0.150, p90 0.561, p99 0.999; 2,500 ships exceed
   0.99 and 456 exceed 0.999. That tail mixes genuine registry/behaviour mismatch with plain
   model uncertainty, so it is a diagnostic score, not a calibrated misreport probability.
   (Every one of the 65,000 ships has a registry row, so it is not a missing-registry
   sentinel.)
7. **Not an inconsistency — the rule explains it.** `ptype_fishing` has `ks = 0.15486`,
   which is *just* above the 0.15 KEEP ceiling, so it falls to RELATIVISE by the documented
   rule (`KEEP iff ks < 0.15 and auc_alone < 0.70`); the other six `ptype_*` have, for
   example, `ks = 0.030–0.155` but the six that are KEEP are those with `ks < 0.15`. The
   cause is the AS sea being ~fishing-heavy, not a rule violation. `type_discrepancy` has
   `ks = 0.0247` so it is KEEP — it is additionally clipped-and-ranked as an AUXILIARY
   diagnostic by the W2 contract (see below).
8. **The unregistered-refit branch is dead in this run.** The kernel has a defensive
   `if not has_lbl.all():` block that refits on all registered ships for ships absent from
   `vessels.csv`, but every one of the 65,000 ships has a `vessel_type` row, so the branch
   never executes. No transductive refit into the reported block occurs; the `ptype` values
   are pure 5-fold OOF and no challenge label is involved.
9. Hygiene: `work/kaggle/out/` is only partly ignored — `.gitignore` covers `*.parquet` and
   `*.csv`, so the parquet and CSVs are safe, but the `.md`, `.txt` and `.log` in that
   directory are untracked and could be swept into a careless `git add`. The durable copies
   are under `work/reports/` and `work/features/`.
10. The kernel warns `float(loss)` on a `requires_grad` tensor during training; cosmetic only
    (affects logging, not the loss value used for the step).

## What is in the repo after this task

- `work/reports/GROUP8_RESULTS.md` (this file, authoritative fetch summary)
- `work/reports/GROUP8_report.md` (kernel narrative, verbatim)
- `work/reports/group8_metrics.csv`, `work/reports/group8_shift_metrics.csv`,
  `work/reports/group8_output.txt` (kernel outputs, verbatim)
- `work/features/fe_group8_manifest.csv` (35-row manifest; the block itself stays in
  `work/kaggle/out/fe_group8.parquet` and is not committed)
