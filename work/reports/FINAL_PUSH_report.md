# FINAL-PUSH — rescue-focused seqp fusion + deeper side-table exploitation

**Status:** both stages run to completion; **nothing adopted** (honest negatives). The live
submission `outputs/submission.csv` (Section 5, **0.3844**) is **untouched**; no candidate
submission was written because no comparison CI vs 0.3844 excludes 0.

- Spec: `work/specs/FINAL_PUSH_spec.md` · SEED **20261210** · bootstrap 1,000 · W-FP-1 / E1–E10.
- Scripts: `work/scripts/rescue_fusion.py` (Stage A), `work/scripts/side_tables.py` +
  `work/scripts/stage_b_model.py` (Stage B).
- Labels TRAIN-only targets/eval; seqp and OVR are model predictions; new features label-free.

---

## Stage A — surgical rescue_assist fusion (seqp + OVR + base)

Every class is taken from the live Section 5 base (`ensemble_add_weighted` × per-class multipliers)
**except** `rescue_assist`. For rescue only, blend base and seqp rescue probabilities
(`beta·seqp + (1−beta)·base`, beta ≤ 0.7) and add the OVR rescue score (`alpha ≤ 0.5`); `(beta,
alpha)` fit per outer fold on folds ≠ k (nested), Section 5 multipliers applied to the rest
unchanged, bounded grids so rescue cannot explode.

| model | OOF macro-F1 |
|---|---:|
| ensemble_add_weighted argmax | 0.3791 |
| Section 5 nested-tuned (live) | 0.3844 |
| **rescue fusion (nested)** | **0.3857** |
| rescue-only F1 (Section 5 → fusion) | 0.2410 → **0.2484** |

Per-fold fitted weights: `(beta, alpha)` = (0.4,0.15) / (0.4,0.2) / (0.4,0.15) / (0.3,0.2) /
(0.0,0.0); median rule (0.4, 0.15).

**Paired bootstrap vs Section 5 (1,000, seed 20261210): Δ = +0.00131, CI [−0.00196, +0.00433],
P(Δ>0)=0.769 → CI spans 0 → NOT adopted.** The seqp rescue probability alone is a much better
ranker (rescue AP: base 0.1845 vs seqp 0.2909) and rescue F1 rises +0.0075, but the macro-level
gain stays inside noise.

---

## Stage B — deeper as-of side-table features + retrain

`side_tables.py` builds **40 new label-free features** as-of each track's `ts_start`, aligned to
all 65,000 ships (written to `work/features/side_tables.parquet`, gitignored/regenerable):

| family | features |
|---|---|
| MPA (point-in-polygon, 120-ping sample/ship) | ping-in-MPA share, slow-in-MPA share, fishing-proxy-in-MPA share, night-slow-in-MPA share, centroid→nearest-boundary distance |
| licences (as-of validity) | as-of rows/gears/sectors, gear entropy, days-to-expiry, **gear-vs-vessel mismatch**, has-fish-gear, expired-asof |
| port calls (as-of, departure ≤ ts_start) | n calls, n ports, repeat-port share, mean duration, days since last/first, region spread, anchor calls, last-is-anchor/commercial |
| registry (as-of) | as-of change count, flag/name changes, distinct flags, **change velocity**, days since first, **FOC transition**, field entropy |
| vessels / owner graph | owner fleet size, owner flag diversity, owner FOC share, owner #flag-changers, owner mean build year, flag fleet size, IMO missing, is-FOC |

Model: LGBM-A + LGBM-B + XGB (same configs as the baseline ensemble) on **KEEP fe1 (53) + Group-8
embeddings (35) + side (40) = 128 features**, C1 primary folds, class-balanced × CONFLEARN
`soft_conflict` weights, soft-vote, then nested Section 5 multipliers + rescue alpha.

| model | OOF macro-F1 |
|---|---:|
| new ensemble soft-vote (128 feats) | 0.3519 |
| **new ensemble + Section 5 nested** | **0.3609** |
| baseline Section 5 (live) | 0.3844 |

**Ablation (isolates the new features):** soft-vote **0.3519 with** side features vs **0.3509
without** → the 40 new side features add only **+0.0010** macro-F1 (inside noise).

**Paired bootstrap vs Section 5: Δ = −0.02353, CI [−0.03247, −0.01483] → clearly worse → NOT
adopted.** The gap is structural: this retrain omits the RELATIVISE (55 cross-sectional) features
and the PAIRWISE edge scores that carry the live pipeline; the new side tables do not close it.

---

## Decisions

| stage | candidate | reason |
|---|---|---|
| A rescue fusion | not written | +0.00131, CI spans 0 |
| B side tables | not written | −0.02353, CI below 0; new features +0.0010 only |

`outputs/submission.csv` unchanged; no `outputs/submission_rescue_fusion.csv` or
`outputs/submission_sidetables.csv` produced.

## Checklist

- **E1 as-of** — side-table events filtered to ≤ `ts_start`; pings are the track itself. ✅
- **E2 nested** — all weights/alphas fit on folds ≠ k; held-out fold predicted only. ✅
- **E8 class balance** — class-balanced × cleaned `soft_conflict` weights on TRAIN folds. ✅
- **W-FP-1 label discipline** — labels TRAIN-only; seqp/OVR are predictions; no test/unlabelled/leaderboard. ✅
- **Determinism** — fixed grids + SEED=20261210 + `random_state`; LGBM deterministic/row-wise; no RNG in Section 5 tuning. Two-run not re-verified byte-for-byte this session (feature parquet regenerable). 
- **No data modification / no credential exposure.** ✅

## Artifacts (tracked, small)

`rescue_fusion_{metrics,bootstrap,params,per_class,fold_metrics}.csv`,
`side_tables_{metrics,bootstrap,params,per_class,fold_metrics}.csv`, plus `rescue_fusion_output.txt`
and `side_tables_output.txt`. `work/features/side_tables.parquet` is gitignored (regenerable via
`uv run work/scripts/side_tables.py`).
