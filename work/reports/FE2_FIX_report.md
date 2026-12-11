# FE2-FIX — manifest hardening, honest symmetry metrics, and finalization

Run tag: FE2-FIX / FE2-FINALIZE · SEED=20261210 · **LABEL-FREE** (no `train_labels.csv`, no
challenge label of any kind is opened by `fe2_encounter.py`). Repo root
`/home/noel/Hack4hack/Hack4Hack - ML Challenge 2`.

## 1. Headline

| item | before FE2-FIX | after FE2-FIX |
|---|---|---|
| Group 6 manifest | KEEP 41 · RELATIVISE 7 · **DROP 13** | KEEP 33 · RELATIVISE 7 · **DROP 21** |
| DROP rule | KS ≥ 0.20, then exact-degeneracy | KS ≥ 0.20 **or** missingness gate, then tightened degeneracy |
| symmetry table | `asymmetry=0.0` hardcoded, `partner_count_symmetric` | computed degree check, `role_rows`/`degree_rows`/`max_degree_diff`/`ships_with_degree_mismatch`, `neighbourhood_reproduced` |
| misnamed columns | `st_tug_assist`, `enc_gap_pre_h_mean` | `st_pair_involves_tug`, `enc_gap_inter_h_mean` |
| BASE metrics tracking | four CSVs described as tracked but not committed | four CSVs added + `.gitignore` exceptions + INDEX line |
| dead code | `X = pd.DataFrame({"__i": ...})` in `baseline_model.py` | removed |
| stray file | 0-byte `-l` in repo root | removed |

Total feature count is unchanged at **61** (65,000 × 64 parquet = `ship_id, split, domain` +
61 features); the fix only redecides existing columns and renames two.

## 2. What changed and why

### 2.1 Degeneracy override tightened (six columns), measured not assumed

The old rule only caught exactly-constant columns (`≤ 2 distinct values` **and** `≤ max(5,
0.1 %)` non-zero) and let stitch/draught columns through with 4–8 non-zero ships out of
65,000. The new rule drops any column with **≤ 0.1 % non-zero ships overall**, or a
low-cardinality flag (`≤ 2 distinct values`) with **≤ 100 non-zero ships**. The gate is applied
on **`!= 0`**, not on positive values only — an earlier draft of this table counted `> 0`, which
understated the signed stitch-gain columns (4 positive vs 7/8 truly non-zero). Measured counts on
the shipped parquet, `!= 0`:

| feature | non-zero (`!= 0`) ships / 65,000 | positive-only (old wording) | old | new |
|---|---|---|---|---|
| `enc_draught_delta_max` | 7 | 7 | KEEP | **DROP** |
| `enc_draught_delta_mean` | 7 | 7 | KEEP | **DROP** |
| `enc_partner_draught_delta_mean` | 7 | 7 | KEEP | **DROP** |
| `enc_stitch_gain_max_m` | 7 | 4 | KEEP | **DROP** |
| `enc_stitch_gain_mean_m` | 8 | 4 | KEEP | **DROP** |
| `enc_stitch_gain_abs_max_m` | 8 | 8 | KEEP | **DROP** |

All six stay below the 65-ship (0.1 %) line under the corrected `!= 0` rule, so the decisions are
unchanged; only the label and the reported counts are corrected.

`enc_stitch_max/n`, `enc_recip_change_n`, `enc_own_change_n`, `enc_partner_change_n`,
`enc_own_sig_change_n`, `enc_partner_sig_change_n` remain **0 non-zero** on all 65,000 ships
and stay dropped under both rules. The kernel log confirms the mechanism: identity-swap pass
over 7,212 episodes scores **stitch > 0 on 0 episodes** and **reciprocal signature change on
0 episodes**, median |stitch_gain| = 0.000 m — transponder fields (`dim_bow`, `dim_stern`,
`firmware`, `ais_class`) are static per ship in this dataset, so mid-track swaps are
structurally absent.

The tightened rule also caught two low-cardinality partner-type flags that the old rule
missed: `st_tug_cargo` (67 non-zero) and `st_tug_tanker` (13 non-zero) → **DROP**. Note this
is a rule boundary worth reviewing: `st_partner_is_tug` (132), `st_tanker_bunker` (185),
`st_partner_is_bunker` (258), `st_pair_involves_tug` (256) and `st_research_pair` (107) stay
KEEP because they exceed 100 ships — they are sparse but not unlearnable, and each is a
2-value flag, so the model can still use their absence/presence.

### 2.2 Missingness gate — the 5-km family is a region proxy in disguise

A column can be stable by KS and still be a region signal if it is *absent here and present
there*. New gate: **|AS NaN fraction − BB NaN fraction| ≥ 0.10 → DROP**, independent of KS.
The 5-km family shows AS 54.2 % missing vs BB 24.3 % missing (gap **0.2996**), so:

- `enc_partners_5km` (KS 0.3248) → DROP (already DROP by KS)
- `enc_episodes_5km` (KS 0.2576) → DROP (already DROP by KS)
- `enc_time_5km_h` (KS **0.0731**, previously KEEP) → **DROP** — this is the case the gate
  exists for; KS alone would have shipped it.

The manifest now carries an explicit `nan_gap` column so the decision is auditable.

### 2.3 1-km / 0.5-km / 0.2-km re-audit

| feature | KS | AS NaN | BB NaN | nan_gap | decision |
|---|---|---|---|---|---|
| `enc_partners_1km` | 0.0494 | 0.9217 | 0.8439 | 0.0778 | KEEP |
| `enc_episodes_1km` | 0.0445 | 0.9217 | 0.8439 | 0.0778 | KEEP |
| `enc_time_1km_h` | 0.0813 | 0.9217 | 0.8439 | 0.0778 | KEEP |
| `enc_partners_0p5km` | 0.0099 | 0.9689 | 0.9435 | 0.0254 | KEEP |
| `enc_episodes_0p5km` | 0.1026 | 0.9689 | 0.9435 | 0.0254 | RELATIVISE |
| `enc_time_0p5km_h` | 0.2012 | 0.9689 | 0.9435 | 0.0254 | DROP (KS) |
| `enc_partners_0p2km` | 0.0048 | 0.9854 | 0.9792 | 0.0062 | KEEP |
| `enc_episodes_0p2km` | 0.1699 | 0.9854 | 0.9792 | 0.0062 | RELATIVISE |
| `enc_time_0p2km_h` | 0.3845 | 0.9854 | 0.9792 | 0.0062 | DROP (KS) |

So the close-range *time* columns are genuine region proxies (KS 0.20 / 0.38) and the 1-km
family survives because its missingness is shared by both seas — but see the flag in §5.1.

### 2.4 Symmetry table made honest

The old table hardcoded `asymmetry=0.0` and called a per-role count "symmetric". Because pair
keys are canonical (`a_ship < b_ship`), a ship legitimately appears in the a-role for some
episodes and the b-role for others, so a per-role difference is **expected**, not an
asymmetry. The fix computes the undirected degree and compares it to the rows actually
consumed by the aggregation:

```
thr_km  pairs  ships  role_rows  degree_rows  asymmetry  max_degree_diff  ships_with_degree_mismatch  episodes_mirrored  neighbourhood_reproduced
5.0     62277  41747  177400     177400       0.0        0                0                           True               True
1.0      4560   8201   14424      14424       0.0        0                0                           True               True
0.5      1561   3037    7604       7604       0.0        0                0                           True               True
0.2       601   1198    5128       5128       0.0        0                0                           True               True
```

New self-check: `undirected degree == consumed (ship,partner) rows for every ship` → PASS at
all four thresholds (max difference 0). Reciprocity itself is unchanged: partner sets are
exact from both roles, 0 mismatches on 8,201 ships at 1 km.

### 2.5 Column renames (misleading names, values unchanged)

- `st_tug_assist` → `st_pair_involves_tug`: the flag says *a tug is involved*, it does not
  assert an assist happened. Disabled/not-under-command status is carried separately by
  `enc_nav2_frac` / `enc_partner_nav2_frac` (`nav_status == 2`) and is never conflated.
- `enc_gap_pre_h_mean` → `enc_gap_inter_h_mean`: it is the mean inter-encounter gap for the
  ship (difference of consecutive episode end→start), not a "pre" gap. The column was and
  remains DROP (KS 0.3794 / PSI 0.7516).

### 2.6 Baseline dead code + BASE tracking

- `baseline_model.py`: removed `X = pd.DataFrame({"__i": np.arange(len(base))})`, which was
  immediately overwritten by the `pd.concat(...)` on the next line. Behaviour-neutral.
- The four BASE metric CSVs (`baseline_metrics.csv`, `baseline_per_class.csv`,
  `baseline_confusion.csv`, `baseline_calibration.csv`) were described as tracked but were
  not committed. `.gitignore` already carries the explicit `!work/reports/baseline_*.csv`
  exceptions; this commit adds the files themselves and the INDEX row that says so.
- `BASELINE_report.md` §7 now states the tracking policy truthfully (all four tracked,
  committed here; the two probability parquets stay gitignored and regenerable).

## 3. Determinism — three runs, byte-identical

`fe2_encounter.py` writes one deterministic log (`fe2_output.txt`, wall clock excluded) and
four data artefacts. Two fresh full runs were executed for this task; the artefacts produced
by the previous FE2-FIX turn (same code, run before this finalization) form a third sample.

| artefact | run 0 (prev. turn) | run 1 (this task) | run 2 (this task) |
|---|---|---|---|
| `work/features/fe2_encounter.parquet` | `160eeabd475bb0b9de75197a779076be` | `160eeabd…` | `160eeabd…` |
| `work/features/fe2_manifest.csv` | `88c382b1c4991e3466cb03f3ec3295a0` | `88c382b1…` | `88c382b1…` |
| `work/reports/fe2_symmetry.csv` | `c1c5c6ccd38db9243ff5d9990242a01b` | `c1c5c6cc…` | `c1c5c6cc…` |
| `work/reports/fe2_shift.csv` | `c64ad4730b4f976bd7f57de61c15d391` | `c64ad473…` | `c64ad473…` |
| `work/reports/fe2_output.txt` | `0e056c01a1809fceb93e37273066abe2` | `0e056c01…` | `0e056c01…` |
| `work/reports/fe2_episodes.parquet` (diagnostic) | — | `586fd0ed54fc38ac02066d9f855fcaac` | `586fd0ed…` |

`cmp` reports **identical** for all five compared artefacts between run 1 and run 2. Wall
clock 1101 s (run 1) and 1265 s (run 2); timing is printed only and excluded from the log
file. Both runs exit 0 with all self-checks PASS, including the new degree check and
`no label-like column`. Decision counts identical: KEEP=33, RELATIVISE=7, DROP=21.

## 4. Baseline still runs and asserts (byte-identical output)

Re-ran `work/scripts/baseline_model.py` after the FE2-FIX changes; exit 0, **14/14 checks
PASS**:

- 15,000 rows, `id,label`, unique, ids == `sample_submission` ids **in order**, 18 allowed
  spellings, no NaN, all strings;
- OOF covers all 25,000 train ships, every fold produced rows;
- **hard DROP guard: 0 of 7 FE1 DROP features in the trained matrix (hits: none)**;
- trained column count 108 == 53 KEEP + 55 RELATIVISE;
- test and OOF probabilities sum to 1.

All tracked outputs are **byte-identical to the pre-run copies** (md5 -c OK):
`outputs/submission.csv` `d834e9fc…`, `baseline_output.txt` `12b73311…`,
`baseline_metrics.csv` `c65b5ec4…`, `baseline_per_class.csv` `eda55eca…`,
`baseline_confusion.csv` `128efb94…`, `baseline_calibration.csv` `cd02e019…`. No model or
submission change was made or needed.

Note the baseline gates on the **FE1** manifest (7 DROP), not FE2; no current model consumes
the FE2 block, so the FE2 DROP set cannot enter a trained matrix today. When FE2 is wired in
(Section 5), the consumer must read `fe2_manifest.csv` and filter `decision != "DROP"` the
same way, because the shipped parquet deliberately contains all 61 columns (DROP columns are
carried for auditability, exactly as in FE1's raw-components cache).

## 5. Flags / things to watch

1. **`enc_time_1km_h` is KEEP but 92.2 % NaN in AS and 84.4 % in BB.** The missingness gate
   passes only because both seas are dominated by missingness (gap 7.8 points). The column is
   therefore mostly "no 1-km encounter", and a downstream model sees an imputed value for
   ~9 of every 10 ships. It is not a region proxy by the gate, but it is far from a dense
   feature; use it with an explicit missingness indicator or prefer the count columns.
2. **Sparse-but-kept flags at the boundary.** `st_research_pair` (107 non-zero) and
   `st_partner_is_tug` (132) sit just above the 100-ship degeneracy line, while
   `st_tug_cargo` (67) and `st_tug_tanker` (13) were dropped. The rule is measured and
   documented, but the cutoff is arbitrary; if a downstream model shows these flags adding
   nothing, DROP them by the same gate rather than special-casing.
3. **`enc_gap_inter_h_mean` is still DROP** (KS 0.3794 / PSI 0.7516). Renaming it did not make
   it safe; do not let the new name imply it is usable.
4. **The block is label-free and, on the TRAIN side, not cross-split.** Because the two seas are
   geographically disjoint there are **no AS–BB pairs**; an AS (TRAIN) ship's features come only
   from other AS TRAIN ships. The only cross-split pairs are within BB (test↔unlabelled/test), which
   never enter a TRAIN row. AS/BB shift statistics are still computed on the same rows the
   features come from, so C1 fold composition must keep encounter components together (it does),
   and BB rows remain transductive among themselves.
5. **Symmetry is now computed, not asserted.** Anyone re-deriving symmetry from the old
   column names (`partner_count_symmetric`, `reciprocal_pair_sets_identical`) will KeyError —
   the table was intentionally renamed to stop the misleading "asymmetric = 0" claim.
6. `fe2_manifest.csv` gained the `nan_gap` column; consumers indexing columns positionally
   (rather than by name) would break. The block parquet gained nothing new but two columns
   were renamed, so any hardcoded `st_tug_assist` / `enc_gap_pre_h_mean` reference must be
   updated.

## 6. E1–E10 audit (unchanged scope, re-confirmed)

- **E1 as-of**: FE2 reads only the three ping files and the static `vessels.csv`
  (`ship_id, vessel_type` for partner-type flags). No port calls, registry history, licences
  or any post-track table is joined, so there is nothing to date-filter.
- **E2 nested CV**: not applicable to a label-free block. Transduction is disclosed; C1's
  primary folds keep encounter components together, and any label model must refit its
  label-derived artefacts inside its own folds.
- **E3 pair labels**: unused — no pair label exists in this pipeline.
- **E4 reproducibility**: SEED=20261210, DuckDB `threads=1`, mergesort ordering, three-run
  byte-identical artefacts (§3).
- **E5 privacy/scope**: training and features computed only from the provided data; no
  Kaggle upload, no external AIS, no AIS-pretrained weights.
- **E6 sentinels**: `heading=511`, `rot=-128`, `nav_status=15` masked before kinematics.
- **E7 duplicates**: exact `(ship_id, ts)` duplicates collapsed before differencing; one
  deterministic representative per `(ship_id, 10-min bucket)`.
- **E8 class weighting**: not applicable (no class labels anywhere in FE2).
- **E9 placeholder submission / leaderboard**: never read.
- **E10 label-free**: self-check `no label-like column` PASS; the script contains no read of
  `train_labels.csv` (grep: only the module docstring's statement of that policy and the
  static `vessels.csv` registry column).
- **Data integrity**: no source data file was modified; all writes are to
  `work/features/` and `work/reports/`.

## 7. Artefacts committed by FE2-FIX

- `work/scripts/fe2_encounter.py` — degeneracy/missingness gate, computed symmetry, renames
- `work/scripts/baseline_model.py` — dead `__i` removed
- `work/features/fe2_encounter.parquet`, `work/features/fe2_manifest.csv`
- `work/reports/fe2_output.txt`, `fe2_symmetry.csv`, `fe2_shift.csv`
- `work/reports/BASELINE_report.md` + the four `baseline_*.csv`
- `work/INDEX.md` (FE2-FIX rows, corrected FE2 headline, BASE tracking row)
- `work/specs/FE2_FIX_spec.md`, `FE2_FIX_REVIEW_spec.md`, `FE2_FINALIZE_spec.md`
- This report. The stray `-l` is deleted; `work/reports/fe2_episodes.parquet` and the two
  baseline probability parquets remain gitignored (regenerable diagnostics).
