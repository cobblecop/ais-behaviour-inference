# COMMIT-GROUP8 — scoped commit report

**Task** `task_b2191000ea77` · **Dispatch** `ctx_84bf1babe708`
**Code commit** `de5544118e6d49926413b43eed3a5ed923e32145` — *GROUP8-FIX: W1/W2/W4 review fixes (relativise-all contract, report text)*.
This report was added by amending that commit to include it; `git log -1 --format=%H` shows the final amended hash, and the code/file diff of record is `de55441`.

## Files in the commit

| path | status |
|---|---|
| `.gitignore` | modified — `!work/features/fe_group8.parquet`, `!work/features/fe_group8_contract.csv`, `work/kaggle/out/` |
| `work/INDEX.md` | modified — GROUP8 rows only (W1 path, W2 contract/transform, W2 residual-AUC diagnostic, W4 text) |
| `work/features/fe_group8.parquet` | added — 14 MB learned block, 65,000 × 38, md5 `fdcb39eed550914fa78d4b67cab8291b` |
| `work/features/fe_group8_contract.csv` | added — 36-row `model_role` contract (RELATIVISE_ALL / AUXILIARY / KEY_NEVER_INPUT) |
| `work/kaggle/group8_kernel.py` | modified — W4 report text + dead-branch comment |
| `work/reports/GROUP8_RESULTS.md` | modified — W4 text, ptype_fishing rule, dead-branch note |
| `work/reports/GROUP8_report.md` | modified — W4 "none crossed the DROP gate" text |
| `work/reports/GROUP8_W2_transform.md` | added — W2 residual adversarial AUC diagnostic |
| `work/reports/group8_smoke_output.txt` | added — local smoke-run log |
| `work/scripts/fe_group8.py` | added — local label-free GROUP8 mirror |
| `work/scripts/group8_transform.py` | added — `relativise_group8()` + `block_adversarial_auc()` |
| `work/specs/GROUP8_spec.md` | added — task spec copy of record |
| `work/specs/GROUP8_REVIEW_spec.md` | added — review spec copy of record |
| `work/specs/GROUP8_FIX_spec.md` | added — W1/W2/W4 fix spec copy of record |
| `work/specs/KAGGLE_PUSH_spec.md` | added — Kaggle push spec (token instructions only; no token value) |
| `work/specs/COMMIT_GROUP8_spec.md` | added — this commit task's spec |
| `work/reports/COMMIT_GROUP8_report.md` | added — this report |

## Scope / hygiene

* **Only GROUP8 paths were staged.** FE2 files were not touched (HEAD was already `c6b6258` FE2-FIX); `work/kaggle/out/` is now gitignored, `work/kaggle/data/` is ignored, and no credentials or token value were staged.
* The stray `-l` file was removed.
* `work/kaggle/out/` remains on disk (fetched Kaggle copies) but is ignored; the durable block is the tracked `work/features/fe_group8.parquet`.
* No Kaggle rerun, no label read, no data-file modification.

## W2 diagnostic committed (for the record)

`work/reports/GROUP8_W2_transform.md` records the seeded adversarial AS-vs-BB AUC before/after the contract transform: **raw 0.9589 → rank 0.9994 → z 1.0000**. The sea gap is multivariate and the residual AUC remains high, so the committed contract requires OOD/grouped validation; it is not a claim that relativisation removes the region signal.

## Final `git status --short`

```
?? work/specs/COMMIT_FINALIZE_spec.md
```

`COMMIT_FINALIZE_spec.md` is another worker's file and was intentionally **not** staged. All GROUP8 paths are committed and the working tree is otherwise clean.
