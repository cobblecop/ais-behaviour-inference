# C2-FIX — reconcile the manifest with the report and remove unsupported claims

Task: `task_ab1a8074d48c` / dispatch `ctx_75dc284c706f`
Workspace: `/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`
Env: repo-local `.venv` (pandas 3.1.2, numpy 2.5.5, sklearn 1.9.1, lightgbm 4.7.0, duckdb 2.0.1,
shapely 2.2.0). Seed: **20261210** everywhere.
Status: **succeeded**.

> ## ✅ LABEL-FREE
> `train_labels.csv` was **never opened**; no label statistic, no label-derived feature/prior/
> threshold, no `sample_submission.csv` label value, no leaderboard, no external data, no token,
> no submission, no behaviour model. The domain discriminator remains **DIAGNOSTIC ONLY**
> (E10 W1 / W-C2-1). No `*.parquet` / `*.csv` data file was modified (MD5s re-verified below).

Inputs reviewed: `work/specs/C2_FIX_spec.md` (findings W1/W2/W3/W4/N1), the committed
`work/reports/c2_feature_manifest.csv` and `work/reports/c2_adversarial_output.txt` (commit
`975aa3c`), `work/reports/C2_report.md`, `work/scripts/c2_adversarial_validation.py`.

---

## 1. What was wrong (confirmed in the C2 commit `975aa3c`)

| # | finding | evidence in the old artefacts |
|---|---|---|
| W1 | `has_imo` was `RELATIVISE` ("coarsen into per-sea quantile buckets") | a **binary** field cannot be bucketed into anything but itself, and its per-sea-rank AUC is 0.7715 — the instruction was not implementable |
| W2 | `draught_mean` was `KEEP` | it is a vessel-size proxy and B3 explicitly requires size relativisation; the KEEP reason ("stable across seas, KS=0.066") ignored the fleet-mix difference |
| W3 | report claimed "best 2-feature depth-3 tree **0.8537**" and "linear model **0.567**" | neither number was in the saved output; the committed probe printed `has_imo` pairs at **1.0000** |
| W4 | report said "single-feature AUCs are all ≈0.50 after ranking" | false for the point-mass rows (`has_imo` 0.7715, `sog_slow_share` 0.7879, `n_port_calls_asof` 0.3939, `frac_in_mpa` 0.1561) |
| N1 | "65,000 × 55" unexplained | no statement that 55 = 51 features + 4 metadata columns |

---

## 2. What changed

### 2.1 Script (`work/scripts/c2_adversarial_validation.py`)

* `has_imo` added to `SPECIAL_DROP` with the reason *"BINARY point mass: 72.9 % AS vs 68.6 % BB
  (single-feature per-sea-rank AUC 0.7715). A binary field has no monotone relativisation and
  quantile bucketing is degenerate, so it cannot be made sea-invariant; exclude it from the model
  input set."* It has **no** `relativised_counterpart` (nothing to point at).
* `draught_mean` moved to a new `SIZE_REL` set, decision **KEEP → RELATIVISE**, reason *"vessel-size
  proxy; the seas carry different size mixes (KS=0.066), so use the per-sea quantile fitted per
  fold (B3 size-relativisation guidance)"*.
* The diagnosis section no longer prints an unsupported conclusion string. It now prints, from the
  data it actually computed:
  * the eight best 2-feature depth-3 trees,
  * the single-feature AUC range on the rank-relativised pruned set (continuous candidates only),
  * the point-mass table **with the decision column**, over *all* candidates,
  * a **linear baseline** (logistic regression, 3-fold, seeded) on the same ranked matrix,
  * a closing sentence derived from those numbers (`best single feature +0.027 → pairs 0.991 →
    tree 1.0000`).
  `has_imo` is dropped from the pruned set, so it no longer appears in the pair probe; the probe
  therefore no longer hides the point-mass effect behind one binary column.

### 2.2 Manifest (`work/reports/c2_feature_manifest.csv`) — regenerated

| decision | before (C2) | after (C2-FIX) | what actually moved |
|---|---:|---:|---|
| DROP | 14 | **15** | `has_imo` **moved in** (from RELATIVISE) |
| RELATIVISE | 25 | **25** | `has_imo` **moved out**, `draught_mean` **moved in** (from KEEP) — one out, one in, net 0 |
| KEEP | 12 | **11** | `draught_mean` **moved out** (to RELATIVISE); `has_imo` was **not** a KEEP row before this fix |
| total | 51 | **51** | — |

`has_imo` was a RELATIVISE row before C2-FIX (the "coarsen into per-sea quantile buckets"
instruction that a binary field cannot honour); it was never in KEEP. The only KEEP→RELATIVISE
move was `draught_mean`. Counts are computed from the manifest file itself, not carried over.
Downstream set sizes changed accordingly: pruned/pruned+relativised = **36** features (was 37),
KEEP-only = **11** (was 12).

### 2.3 Report (`work/reports/C2_report.md`)

* §1: KEEP-only **0.8007 ± 0.0030** (was 0.8004 ± 0.0026), sanity **0.5039 ± 0.0068** (was
  0.5027 ± 0.0043); the 0.8537/0.567 claims are gone, replaced by the saved probe numbers
  (best pair **0.9910** = `frac_in_mpa + depth_mean`, linear **0.5325**).
* §2: matrix shape stated explicitly — **65,000 rows × 55 columns = 51 candidate features + 4
  metadata columns** (`ship_id`, `split`, `domain`, `track_start_utc`).
* §3: ladder rows for F and D updated to the regenerated values; the permutation-importance
  sentence no longer quotes stale magnitudes (it points at the log).
* §4(a): point-mass values quoted exactly (raw AUC → per-sea-rank AUC): `draught_std`
  0.5024 → 0.0127, `has_imo` 0.4789 → 0.7715, `sog_slow_share` 0.4956 → 0.7879,
  `n_port_calls_asof` 0.5230 → 0.3939, `frac_in_mpa` 0.5100 → 0.1561 — plus the resulting
  decisions (three DROP outright, two RELATIVISE as coarse buckets only).
* §4(b): rewritten. It no longer claims "all single-feature AUCs ≈ 0.50". It now says continuous
  candidates are ≈ 0.50 after per-sea ranking (max **0.527**, median **0.498**, best single feature
  only +0.027 above chance, linear model **0.5325**), while *point-mass/binary* rows stay separable
  and are handled by buckets or DROP; then the joint-structure evidence (best pair 0.9910,
  5 features 0.9834, 36 features 1.0000).
  *C2-FIX2 correction:* the accompanying "continuous only" range originally quoted
  `min 0.161`, but 0.161 was `frac_in_mpa` — a point mass that this very release moves out of the
  continuous class. The range is now computed over genuine continuous candidates only
  (**min 0.456 `dshore_min`**, median **0.500**, max **0.527** `cur_along_cog`, n = 32); see
  `C2_FIX2_report.md`.
* §4(c): 0.8007 ± 0.0030 over the 11 KEEP features.
* §6: DROP/RELATIVISE/KEEP lists and counts match the manifest exactly (15/25/11 = 51), with the
  two moved entries called out.
* §8: new artefact MD5s; §9: C2-FIX files listed.

---

## 3. Regenerated numbers (from the committed log)

```
variant                                         mean AUC      sd     min     max
A  full candidate set                             1.0000  0.0000  1.0000  1.0000
A' full, owner-GroupKFold                         1.0000  0.0000  1.0000  1.0000
B  pruned (absolute values)                       0.9999  0.0000  0.9999  0.9999
C  pruned + per-sea z                             1.0000  0.0000  1.0000  1.0000
C' pruned + per-sea z, owner-GroupKFold           1.0000  0.0000  1.0000  1.0000
E  pruned + per-sea rank, owner-GroupKFold        1.0000  0.0000  1.0000  1.0000
F  KEEP-only (all RELATIVISE dropped)             0.8007  0.0030  0.7976  0.8049
G  final manifest set (KEEP + RELATIVISE=rank)    1.0000  0.0000  1.0000  1.0000
G' final manifest set, owner-GroupKFold           1.0000  0.0000  1.0000  1.0000
H  minimal independent set (5 feats, rank)        0.9834  0.0004  0.9829  0.9841
D  sanity: unlabelled vs test (BB only)           0.5039  0.0068  0.4948  0.5125
```

Probe section (verbatim highlights):

```
    0.9910  frac_in_mpa + depth_mean
    ...
  single-feature AUC on the rank-relativised PRUNED set, continuous candidates only:
    min=0.161 max=0.527 median=0.498      # C2-FIX2: this line was wrong - 0.161 was
                                          # `frac_in_mpa`, a point mass, not continuous
  point-mass / binary candidates (all candidates, decision shown):
    draught_std   rank-AUC=0.0127  decision=DROP
    mpa_zone_id   rank-AUC=0.1561  decision=DROP
    frac_in_mpa   rank-AUC=0.1561  decision=RELATIVISE
    sog_slow_share rank-AUC=0.7879 decision=DROP
    has_imo       rank-AUC=0.7715  decision=DROP
    n_port_calls_asof rank-AUC=0.3939 decision=RELATIVISE
  linear model (logistic regression, 3-fold) on the same ranked matrix: AUC=0.5325
```

**Conclusion unchanged:** full 1.0000 → pruned 0.9999 → pruned+relativised **residual 1.0000**
(per-sea z *and* per-sea rank), KEEP-only 0.8007, BB-internal sanity 0.5039. The AS↔BB gap is
multivariate; feature pruning cannot close it, and the fix is C1's OOD folds plus BB-side domain
adaptation.

---

## 4. Determinism and integrity

Two consecutive runs after the fix are byte-identical (`md5sum` + `cmp` on stdout):

```
1073b383ea91299b1596d14861255245  work/reports/c2_feature_manifest.csv
833973474f469310f4c7961a323dc576  work/reports/c2_adversarial_output.txt
884f5467e8cf6bb33529f714812cf0a0  work/reports/c2_candidate_matrix.parquet
```

The run also writes nothing to stderr (the logistic-regression convergence warning is suppressed
inside a context manager; the value `0.5325` is deterministic under the fixed seed).

Data MD5s (unchanged vs the A1 baseline):

```
92158e8ca63b833675ee09c5831e55fa  train_pings.parquet
324587a9e8ea364a7f683bcaf61a3b3a  unlabelled_pings.parquet
c984c15eca3a367dc93f348fa61ce5ba  test_pings.parquet
006ddf2dc2058092f32a68430ad916ce  port_calls.csv
33c88ca114af4fad69afb310dca334e5  ports.csv
6301dfaba6d833543e25dfb4022b086b  protected_zones.csv
11171f9f6237756c8b5b597f337c22cc  sectors.csv
6c28775d952e7e05397a6e77dc2d074   vessels.csv
```

---

## 5. E1–E10 audit (this task)

| gate | touched? | how |
|---|---|---|
| E1 as-of | **respected (unchanged)** | the `port_calls` filter (`departure < track_start`) is untouched by this fix; same kept counts as C2 (31,194/37,555 train, 33,341/37,304 unlabelled, 20,130/22,602 test) |
| E2 nested cross-fitting | **informed** | no behaviour model; the manifest still requires every `RELATIVISE` transform to be fitted per fold |
| E3 pair-label discipline | n/a | no labels, no encounter graph |
| E4 reproducibility | **met** | two runs byte-identical (hashes above); no data file touched |
| E5 Kaggle privacy | honoured | no token, no upload, no external data |
| E6 sentinel masking | unchanged | `heading=511`, `rot=-128`, `nav_status=15` masked before use |
| E7 duplicate aggregation | unchanged | dedup-aware `n_dedup` / `ping_rate_per_h` |
| E8 uniform/balanced weights | n/a-ish | diagnostic only, AUC-based |
| E9 no sample_submission/LB signal | **honoured** | never read |
| E10 audit log | **this table** | recorded under W-C2-1 (extended: the manifest fix and the linear probe are still diagnostic-only) |

**Label access:** none (`grep -n "train_labels" work/scripts/c2_adversarial_validation.py` → no
match). **Waivers:** none needed.

---

## 6. Files changed

- `work/scripts/c2_adversarial_validation.py` — decision rules (`has_imo` → DROP, `draught_mean` →
  RELATIVISE) and the backed, self-describing diagnosis/probe section.
- `work/reports/c2_feature_manifest.csv` — regenerated (15 DROP / 25 RELATIVISE / 11 KEEP).
- `work/reports/c2_adversarial_output.txt` — regenerated (new ladder + probe).
- `work/reports/C2_report.md` — §1/§2/§3/§4/§6/§8/§9 reconciled to the saved output.
- `work/reports/C2_FIX_report.md` — this report.
- `work/INDEX.md` — C2-FIX spec/report rows added.

### 6.1 Regeneration provenance (required disclosure)

`work/reports/c2_feature_manifest.csv` and `work/reports/c2_adversarial_output.txt` were
**regenerated in C2-FIX** (this commit) and **again in C2-FIX2** (the next commit, which changed
only the "continuous candidates only" range and the `ALREADY_RELATIVE` set — the manifest decisions
and all AUC figures are unchanged in C2-FIX2, so the manifest MD5 is identical there). The
`c2_candidate_matrix.parquet` cache was rebuilt in both runs and is bit-identical
(`884f5467e8cf6bb33529f714812cf0a0`), confirming the feature build itself did not change.

## 7. What is left

* Nothing on the C2 side. A3/A4/A5 must use the manifest as the gate: `DROP` never (in any
  encoding), `RELATIVISE` only as a per-fold per-sea quantile/bucket (`has_imo` is now excluded
  entirely), `KEEP` as "not additionally pruned" — and must validate on C1's OOD folds, because the
  residual AS↔BB separability stays at 1.0000 even after relativisation.
