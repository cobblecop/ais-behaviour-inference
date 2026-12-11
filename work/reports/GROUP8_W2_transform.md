# GROUP8 W2 — relativisation diagnostic (label-free)

Seeded 5-fold adversarial AS-vs-BB AUC over the learned block, before vs after per-sea / per-fold relativisation (`work/scripts/group8_transform.py`, SEED=20261210).

| block variant | adversarial AUC | folds |
|---|---|---|
| raw | 0.9589 ± 0.0015 | [0.9593, 0.9611, 0.959, 0.9586, 0.9564] |
| rank | 0.9994 ± 0.0001 | [0.9996, 0.9993, 0.9992, 0.9993, 0.9993] |
| z | 1.0000 ± 0.0000 | [1.0, 1.0, 1.0, 1.0, 0.9999] |

Residual AUC after `rank` relativisation: **0.9994**. This is still high — the sea gap is **multivariate**; downstream models must use OOD / grouped (leave-one-region-out) validation, not AS-internal CV.

Contract enforced by this module:
- embeddings + reconstruction errors → **RELATIVISE_ALL** (never used raw);
- `ptype_*` / `type_discrepancy` → **AUXILIARY** (clipped to [0,1] then ranked; diagnostic);
- `split` / `domain` → **NEVER model inputs** (dropped by `relativise_group8`).
