# SEQ-MERGE — the Kaggle sequence model as an ensemble member (rejected)

**Workspace:** `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2` · **SEED:** `20261210`
**Status:** **evaluated, NOT adopted — no candidate submission written.** The sequence model adds
to the base ensemble (nested add **0.3841** vs base **0.3791**, Δ +0.0050, CI
[+0.0003, +0.0099] excluding 0) but it does **not** beat the live Section 5 scheme
(**0.3844**; Δ −0.0003, CI [−0.0054, +0.0047], p>0=0.436). `outputs/submission.csv` is untouched
and no `outputs/submission_seq.csv` was written.

---

## Kernel fetch

- Kernel `noelsams/dark-fleet-seq` reached **COMPLETE** (version 3) after two failed pushes:
  - v1 **ERROR**: labels dataset mounted at `/kaggle/input/datasets/noelsams/...` (dataset not yet propagated) → `FileNotFoundError`.
  - v2 **ERROR**: path resolution fixed (inputs found), but a `NameError: patience` in the early-stop branch.
  - **v3 COMPLETE**: run ≈ 142 s on `cuda`, L=64, best epochs `[9, 12, 12, 13, 12]`.
- Outputs downloaded to `work/kaggle/seq-out/`: `seq_oof_probs.parquet` (**25,000×22**),
  `seq_test_probs.parquet` (**15,000×20**), `seq_metrics.csv`, `seq_per_class.csv`,
  `seq_fold_metrics.csv`, `SEQ_report.md`, `seq_config.json` — shapes verified.

## Sequence-alone (C1 OOF, TRAIN only)

| model | OOF macro-F1 | top-1 |
|---|---:|---:|
| seq (CNN+BiGRU+attention) | **0.3205** | 0.4192 |
| ensemble_add_weighted base | **0.3791** | 0.4963 |
| Section 5 nested-tuned | **0.3844** | — |

Per-fold seq macro-F1: 0.3190 / 0.3171 / 0.3127 / 0.3236 / 0.2969 (top-1 0.402–0.455). A strong
standalone model on a raw-sequence representation, but clearly below the tabular ensemble.

## Nested ensemble-add (fold k weight fit on folds ≠ k only)

| fold | w_seq | base | seq | add |
|---:|---:|---:|---:|---:|
| 0 | 0.25 | 0.3834 | 0.3190 | 0.3860 |
| 1 | 0.25 | 0.3991 | 0.3171 | 0.4100 |
| 2 | 0.25 | 0.3813 | 0.3127 | 0.3805 |
| 3 | 0.25 | 0.3644 | 0.3236 | 0.3699 |
| 4 | 0.55 | 0.3597 | 0.2969 | 0.3632 |
| **OOF** | — | **0.3791** | — | **0.3841** |

**Paired bootstrap (1,000, seed 20261210):**

| comparison | Δ | CI lo | CI hi | p(Δ>0) |
|---|---:|---:|---:|---:|
| nested add vs base (0.3791) | +0.00503 | +0.00033 | +0.00994 | 0.982 |
| nested add vs Section 5 (0.3844) | −0.00029 | −0.00542 | +0.00465 | 0.436 |

The add is a genuine improvement *over the base ensemble*, but statistically indistinguishable
from (and marginally below) the live Section 5 nested-multiplier scheme — so the extra model buys
nothing on top of it.

## Per-class deltas (add − Section 5)

| class | n | s5 F1 | add F1 | Δ |
|---|---:|---:|---:|---:|
| **rescue_assist** | 97 | 0.2410 | **0.3077** | **+0.0667** |
| purse_seining | 1723 | 0.7166 | 0.7309 | +0.0144 |
| mpa_fishing | 542 | 0.1960 | 0.2071 | +0.0111 |
| fuel_transfer | 634 | 0.3489 | 0.3552 | +0.0063 |
| at_anchor | 2837 | 0.6534 | 0.6574 | +0.0041 |
| tanker_transit | 3461 | 0.5169 | 0.5211 | +0.0042 |
| **drifting_breakdown** | 757 | 0.3562 | 0.3084 | **−0.0479** |
| **longlining** | 2086 | 0.3645 | 0.3298 | **−0.0346** |
| cargo_transit | 4441 | 0.6144 | 0.6025 | −0.0119 |
| (others) | — | — | — | ≤ ±0.01 |

The sequence model is notably better at `rescue_assist` (random-walk/tow patterns are visible in
raw step sequences) but its weaker `drifting_breakdown`/`longlining` cancel that out in macro-F1.

## Decision and reproduction

- **Not adopted.** The nested add fails the adoption test against the live scheme (does not beat
  0.3844; CI vs Section 5 spans 0). No candidate submission was written; no submission file was
  modified.
- Determinism: the merge script is RNG-free apart from the fixed-seed bootstrap; two runs are
  byte-identical across `seq_merge_metrics.csv`, `seq_merge_per_class.csv`,
  `seq_merge_fold_metrics.csv`, `seq_merge_bootstrap.csv`, `seq_merge_weights.csv` (md5-checked).
  The kernel itself ran once (GPU); seeds/flags fixed and recorded in `seq_config.json`.
- Input hashes: base `c7bd513f…`, seq OOF `1f556ba985147ad234ae376667535ad1`, seq test
  `42308eb79406936a0f3095e90765f9e6`, `section5_multipliers.csv` `9564c15f…`.

## E1–E10 audit (SEQ-MERGE scope)

| rule | status | note |
|---|---|---|
| E1 as-of temporal joins | **PASS** | sequences from the ship's own ordered pings only |
| E2 nested cross-fitting | **PASS** | add-weight fitted on folds ≠ k only; Section 5 OOF reconstructed from its per-fold multipliers; no outer-fold leakage |
| E3 pair-label discipline | **N/A** | no pair features |
| E4 reproducibility | **PASS** | code + report + metrics committed; merge two-run byte-identical; kernel config/log saved |
| E5 Kaggle privacy | **PASS** | private assets only; token only via `KAGGLE_API_TOKEN`; never printed/copied/logged/committed |
| E6-E8 mask/dups/weights | **PASS** | inherited from the kernel (heading 511 masked, (ship_id,ts) dedup, class-balanced × soft weights) |
| E9 no sample_submission/leaderboard | **PASS** | sample_submission read only inside the (skipped) candidate writer; its labels never used; no leaderboard |
| E10 audit + waivers | **PASS** | this section; W-SEQM-1 |

**Waiver W-SEQM-1:** no token or raw data committed; the candidate was correctly withheld.

## Deliverables

| path | content |
|---|---|
| `work/scripts/seq_merge.py` | nested add evaluation + guarded candidate writer |
| `work/reports/SEQ_MERGE_report.md` | this report |
| `work/reports/seq_merge_{metrics,per_class,fold_metrics,bootstrap,weights}.csv` | tracked metrics |
| `work/kaggle/seq-out/` | downloaded kernel outputs (parquets gitignored) |
| `work/kaggle/seq-out/dark-fleet-seq.log` | kernel run log (gitignored) |