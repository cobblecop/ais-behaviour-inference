# C2-FIX2 — continuous-vs-point-mass labelling and provenance correction

Task: `task_7ee8441fd295` / dispatch `ctx_6dce6408993a`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1, lightgbm 4.7.0, duckdb 2.0.1,
shapely 2.2.0). Seed: **20261210** everywhere.
Status: **succeeded**.

> ## ✅ LABEL-FREE
> `train_labels.csv` was **never opened**; no label statistic, no label-derived feature/prior/
> threshold, no `sample_submission.csv` label value, no leaderboard, no external data, no token,
> no submission, no behaviour model. The discriminator stays **DIAGNOSTIC ONLY** (E10 W1 /
> W-C2-1). No `*.parquet` / `*.csv` data file was modified (MD5s in §5).

Inputs: `work/specs/C2_FIX2_spec.md` (findings W1/W2/N1/N2), the C2-FIX commit `b2e2bcb`.

---

## 1. The defect (W1)

The C2-FIX log printed:

```
single-feature AUC on the rank-relativised PRUNED set, continuous candidates only:
  min=0.161 max=0.527 median=0.498
```

The series was computed over `num_cols` — **every** non-categorical column of the pruned set —
so it silently included point masses. The `0.161` was `frac_in_mpa`, a feature that is exactly
`0.0` for ~97 % of ships in both seas; it is the *headline point-mass example* in §4(a) of the
same report. Calling it "continuous" is the mistake the reviewer caught: a value whose per-sea
rank AUC is 0.1561 is by definition not neutralised by ranking.

## 2. The fix (W1)

`work/scripts/c2_adversarial_validation.py` now classifies before it reports:

```python
point_mass = set(res[((res - 0.5).abs() > 0.05)].index)      # cannot be relativised
low_card   = {c for c in num_cols if Xs[c].nunique() <= 10}  # binary / few-value flags
cont_cols  = [c for c in num_cols if c not in point_mass and c not in low_card]
```

and prints the exclusion set, the sample size and the min/max **with the feature names**:

```
  excluded from the continuous range (point mass / binary): frac_in_mpa, n_port_calls_asof
  single-feature AUC on the rank-relativised PRUNED set, GENUINE CONTINUOUS candidates only
  (n=32): min=0.456 (dshore_min) median=0.500 max=0.527 (cur_along_cog)
  ...
  -> the best GENUINELY CONTINUOUS feature is 0.027 above chance (cur_along_cog), but pairs
     reach 0.991 and a tree model 1.0000: the AS/BB difference is JOINT (multivariate), not
     marginal.
```

**Corrected range: min 0.456 (`dshore_min`), median 0.500, max 0.527 (`cur_along_cog`), n = 32.**

Only two point-mass rows remain *inside* the pruned set — `frac_in_mpa` and `n_port_calls_asof`
(both RELATIVISE-as-coarse-buckets). The other point-mass/contaminated fields
(`has_imo`, `draught_std`, `sog_slow_share`, `mpa_zone_id`, `last_port_id_asof`) are already
**DROP** rows after C2-FIX and therefore never enter the pruned matrix at all
(`vessel_type_code` / `flag_code` are categorical and excluded from `num_cols` by construction).

### 2.1 The 0.1561 vs 0.161 reconciliation, in one line

`0.161` was **`frac_in_mpa` measured on a 13,000-row deterministic subsample**; `0.1561` is the
**same feature on all 65,000 ships** in the manifest's `residual_auc_after_per_sea_rank` column.
They are the same number up to subsampling noise, and `frac_in_mpa` is a point mass in both. The
error was never the value — it was the *label* "continuous candidate".

---

## 3. Provenance table corrected (W2)

`C2_FIX_report.md` §2.2 previously implied `has_imo` had been in `KEEP` and was "added" to DROP
from outside the manifest. The actual history:

| decision | before (C2) | after (C2-FIX) | what moved |
|---|---:|---:|---|
| DROP | 14 | **15** | `has_imo` **in** (from RELATIVISE) |
| RELATIVISE | 25 | **25** | `has_imo` **out**, `draught_mean` **in** (from KEEP) — net 0 |
| KEEP | 12 | **11** | `draught_mean` **out** (to RELATIVISE); `has_imo` was **not** KEEP |
| total | 51 | **51** | — |

The table in `C2_FIX_report.md` §2.2 now reads exactly like this.

---

## 4. Script cleanup (N1) and regeneration note (N2)

* `has_imo` removed from `ALREADY_RELATIVE` (it belongs to `SPECIAL_DROP` only). Precedence is
  unchanged and explicit: `MANDATED_DROP` / `SPECIAL_DROP` / `owner_fleet_size` are checked
  **before** `CATEGORICAL`, `SIZE_REL`, `DIST_ABS`, `ALREADY_RELATIVE` and the KS/point-mass
  rules, so a feature listed in `SPECIAL_DROP` can never be re-admitted by a later branch.
* `C2_FIX_report.md` §6.1 (new) states the regeneration history explicitly: the manifest and the
  output were regenerated in **C2-FIX** and **again in C2-FIX2**; the manifest decisions and every
  AUC are unchanged in C2-FIX2 (manifest MD5 identical), and `c2_candidate_matrix.parquet` is
  bit-identical across all four runs of both fixes (`884f5467…`), which proves the feature build
  itself did not change.

---

## 5. Determinism and integrity

Two consecutive C2-FIX2 runs are byte-identical (`md5sum` + `cmp` on stdout, stderr empty):

```
1073b383ea91299b1596d14861255245  work/reports/c2_feature_manifest.csv   (unchanged by C2-FIX2)
501999b9f8cd9c9279b938b5506d55c1  work/reports/c2_adversarial_output.txt  (probe wording corrected)
884f5467e8cf6bb33529f714812cf0a0  work/reports/c2_candidate_matrix.parquet
```

Unchanged results: A 1.0000, A' 1.0000, B 0.9999, C/C' 1.0000, E 1.0000, **F 0.8007 ± 0.0030**,
G/G' 1.0000, H 0.9834 ± 0.0004, **D 0.5039 ± 0.0068**, best pair 0.9910, linear 0.5325.

Data MD5s (unchanged vs the A1 baseline):

```
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
006ddf2dc2058092f32a68430ad916ce  port_calls.csv
33c88ca114af4fad69afb310dca334e5  ports.csv
6301dfaba6d833543e25dfb4022b086b  protected_zones.csv
11171f9f6237756c8b5b597f337c22cc  sectors.csv
6c28775d952e7e05397a6e77dc2d0978  vessels.csv
```

---

## 6. E1–E10 audit (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **respected (unchanged)** | `port_calls` filter (`departure < track_start`) untouched; same kept counts as C2 |
| E2 nested cross-fitting | **informed** | no behaviour model; error-bar and relativisation instructions unchanged |
| E3 pair-label discipline | n/a | no labels, no encounter graph |
| E4 reproducibility | **met** | two runs byte-identical (hashes above); no data file modified |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | unchanged | `heading=511`, `rot=-128`, `nav_status=15` masked before use |
| E7 duplicate aggregation | unchanged | dedup-aware `n_dedup` / `ping_rate_per_h` |
| E8 uniform/balanced weights | n/a-ish | diagnostic only, AUC-based |
| E9 no sample_submission/LB signal | **honoured** | never read |
| E10 audit log | **this table** | still covered by W-C2-1 (diagnostic-only) |

**Label access:** none. **Waivers:** none needed.

---

## 7. Files changed

- `work/scripts/c2_adversarial_validation.py` — genuine-continuous classification before the range
  is reported (plus feature names in the print), `has_imo` removed from `ALREADY_RELATIVE`.
- `work/reports/C2_FIX2_report.md` — this report.
- `work/reports/c2_adversarial_output.txt` — regenerated (corrected probe lines).
- `work/reports/C2_report.md` — header note + §1/§4(a)/§4(b) continuous-range numbers, §8 MD5.
- `work/reports/C2_FIX_report.md` — §2.2 provenance table, §3 probe quote annotated, §4(b)
  correction note, new §6.1 regeneration provenance.
- `work/INDEX.md` — C2-FIX2 spec/review/report rows.

## 8. What is left

Nothing on the C2 side. The scientific conclusion is unchanged and now fully backed by saved
output: the AS↔BB difference is **joint/multivariate** (best continuous single feature +0.027,
linear 0.5325, best pair 0.9910, 36-feature tree 1.0000, KEEP-only 0.8007), so feature pruning
cannot close it — A3/A4/A5 must gate on the manifest (`DROP` never, `RELATIVISE` only as per-fold
per-sea quantiles/buckets) and validate on C1's OOD folds.
