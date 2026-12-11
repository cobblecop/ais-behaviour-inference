#!/usr/bin/env python
"""GROUP8 W2 — LABEL-FREE per-sea / per-fold relativisation of the learned block.

*** LABEL-FREE. This module never opens train_labels.csv, the placeholder submission, the
    leaderboard or external AIS data. The only key it consumes is the label-free `domain`
    (AS / BB) sea membership that already travels inside the GROUP8 parquet. ***

Why this exists
---------------
The GROUP8 block is transductive and region-carrying: a seeded 5-fold adversarial
AS-vs-BB AUC of 0.9619 ± 0.0017 (work/reports/group8_metrics.csv) means the block is
almost fully sea-separable. The shift audit's per-feature KEEP / RELATIVISE labels describe
*one-dimensional* marginal shift only; they do NOT license feeding 23 "KEEP" dimensions in as
raw inductive features. This module enforces the actual production contract:

  * EVERY embedding (`emb_00..emb_23`) and EVERY reconstruction error
    (`recon_err_mean/p95/max`) is **RELATIVISE_ALL**: rank / quantile transformed per sea,
    fitted on the training-fold AS ships plus the label-free BB pool — never on the whole
    training set including the row being transformed.
  * `ptype_*` and `type_discrepancy` are **AUXILIARY**: clipped to their valid range and
    rank-transformed per sea, used as diagnostics / weak side inputs, never as the primary
    signal (`type_discrepancy` is a diagnostic score, not a calibrated misreport probability).
  * `split` and `domain` are **NEVER model inputs** — they are the sea key used to *fit*
    the transform and are dropped from the returned frame.

API
---
    from work.scripts.group8_transform import relativise_group8, block_adversarial_auc

    rel  = relativise_group8(block, folds=fold_series, method="rank")
    diag = block_adversarial_auc(rel, block, method="rank")

`relativise_group8` is idempotent in the sense that re-running with the same seed, folds and
method reproduces the same numbers (rank/z are deterministic given the reference sample).

Run (repo root, pinned env):
    uv run work/scripts/group8_transform.py            # residual-AUC diagnostic for the block
    uv run work/scripts/group8_transform.py --write    # also write fe_group8_rel.parquet
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
REPORTS = REPO / "work" / "reports"

BLOCK_PARQUET = FEAT / "fe_group8.parquet"
REL_PARQUET = FEAT / "fe_group8_rel.parquet"
CONTRACT_CSV = FEAT / "fe_group8_contract.csv"
SHIFT_CSV = REPORTS / "group8_shift_metrics.csv"
FOLDS_CSV = REPORTS / "c1_folds_primary.csv"
DIAG_MD = REPORTS / "GROUP8_W2_transform.md"

SEED = 20261210

# --- column groups (the W2 contract) ------------------------------------------------
EMB_COLS = [f"emb_{j:02d}" for j in range(24)]
RECON_COLS = ["recon_err_mean", "recon_err_p95", "recon_err_max"]
AUX_COLS = [f"ptype_{t}" for t in ("fishing", "cargo", "tanker", "research",
                                   "reefer", "bunker", "tug")] + ["type_discrepancy"]
RELATIVISE_ALL_COLS = EMB_COLS + RECON_COLS          # primary, always relativised
KEY_COLS = ("ship_id", "split", "domain")

# model_role: how Section 5 may consume each column
MODEL_ROLE = {**{c: "RELATIVISE_ALL" for c in RELATIVISE_ALL_COLS},
              **{c: "AUXILIARY" for c in AUX_COLS}}

SUFFIX = "_g8rel"


# --------------------------------------------------------------------------- core transform
def _ecdf_rank(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Average-rank percentile of `x` within the reference sample `ref` (both 1-D)."""
    r = np.sort(ref[np.isfinite(ref)])
    n = r.size
    if n == 0:
        return np.full(x.shape, np.nan, dtype=np.float64)
    lo = np.searchsorted(r, x, side="left")
    hi = np.searchsorted(r, x, side="right")
    return (lo + hi) / (2.0 * n)


def _robust_z(ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    """Per-sea robust z: (x - median) / IQR of the reference sample."""
    r = ref[np.isfinite(ref)]
    if r.size == 0:
        return np.full(x.shape, np.nan, dtype=np.float64)
    med = float(np.median(r))
    q75, q25 = np.percentile(r, [75, 25])
    iqr = float(q75 - q25)
    if not np.isfinite(iqr) or iqr <= 0:
        iqr = float(np.std(r)) or 1.0
    return (x - med) / iqr


def _apply(method: str, ref: np.ndarray, x: np.ndarray) -> np.ndarray:
    if method == "rank":
        return _ecdf_rank(ref, x)
    if method == "z":
        return _robust_z(ref, x)
    raise ValueError(f"unknown method {method!r} (use 'rank' or 'z')")


def relativise_group8(
    block: pd.DataFrame,
    folds: pd.Series | None = None,
    *,
    method: str = "rank",
    sea_col: str = "domain",
    split_col: str = "split",
    emb_cols: list[str] | None = None,
    rec_cols: list[str] | None = None,
    aux_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Per-sea, per-fold relativisation of the GROUP8 block (label-free).

    Parameters
    ----------
    block : per-ship DataFrame with `ship_id`, `split`, `domain` and the 35 features.
    folds : optional Series indexed by `ship_id` giving the C1 primary fold of **AS** ships.
        When given, an AS ship's value is relativised against the reference built from the
        AS ships of the *other* folds (out-of-fold fit) — a row's own fold never contributes
        to its own reference. Ships without a fold (the label-free BB pool) are always
        relativised against the BB-pool reference.
    method : ``"rank"`` (empirical-CDF percentile in [0, 1], exact marginal equalisation)
        or ``"z"`` (per-sea robust z: median / IQR).

    Returns
    -------
    DataFrame with `ship_id` + one ``<feature>_g8rel`` column per RELATIVISE_ALL / AUXILIARY
    feature. `split` / `domain` are **dropped** (never model inputs). No rows are dropped and
    the original block is not modified.
    """
    emb_cols = list(EMB_COLS if emb_cols is None else emb_cols)
    rec_cols = list(RECON_COLS if rec_cols is None else rec_cols)
    aux_cols = list(AUX_COLS if aux_cols is None else aux_cols)
    feat_cols = emb_cols + rec_cols + aux_cols
    assert set(feat_cols) == set(RELATIVISE_ALL_COLS + AUX_COLS), \
        "relativise_group8 must transform all 27 RELATIVISE_ALL + 8 AUXILIARY features"

    out = pd.DataFrame({"ship_id": block["ship_id"].to_numpy()})
    is_as = (block[sea_col] == "AS").to_numpy()
    fold = None
    if folds is not None:
        fold = block["ship_id"].map(folds).to_numpy()  # NaN for BB rows

    for c in feat_cols:
        v = block[c].to_numpy(dtype=np.float64).copy()
        if c in aux_cols:  # auxiliary: clip to valid range first (all are probabilities)
            v = np.clip(v, 0.0, 1.0)
        res = np.full(v.shape, np.nan, dtype=np.float64)

        # --- BB rows: reference = whole label-free BB pool (no folds there) ---
        if (~is_as).any():
            ref_bb = v[~is_as]
            res[~is_as] = _apply(method, ref_bb, v[~is_as])

        # --- AS rows: out-of-fold reference (own fold never contributes) ---
        if is_as.any():
            if fold is None or np.all(pd.isna(fold[is_as])):
                # no folds supplied: fit on the AS training pool as a whole (documented fallback)
                ref_as = v[is_as]
                res[is_as] = _apply(method, ref_as, v[is_as])
            else:
                for k in pd.unique(fold[is_as]):
                    in_k = is_as & (fold == k)
                    tr = is_as & (fold != k)
                    ref_as = v[tr] if tr.sum() >= 2 else v[is_as]
                    res[in_k] = _apply(method, ref_as, v[in_k])

        out[c + SUFFIX] = res

    return out


def model_input_columns(rel: pd.DataFrame) -> list[str]:
    """The columns Section 5 may pass to a model: relativised features only."""
    return [c for c in rel.columns if c.endswith(SUFFIX)]


def write_contract(block: pd.DataFrame) -> pd.DataFrame:
    """Emit the machine-readable W2 contract (supersedes the marginal-shift `decision`).

    `decision` in the kernel manifest is a *one-dimensional* KS/PSI/AUC classification; it
    does not license raw use of a "KEEP" dimension. This table is the authoritative
    downstream contract. `auc_raw` keeps the **sign** of the single-feature AUC against the
    sea (the manifest only stored `auc_alone = max(auc, 1-auc)`, which erases orientation).
    """
    y = (block["domain"] == "AS").to_numpy().astype(int)
    group_of = {**{c: "8a-embedding" for c in EMB_COLS},
                **{c: "8b-reconstruction" for c in RECON_COLS},
                **{c: "8c-registry-type" for c in AUX_COLS}}
    shift = None
    if SHIFT_CSV.exists():
        shift = pd.read_csv(SHIFT_CSV).set_index("feature")

    rows = []
    for c in RELATIVISE_ALL_COLS + AUX_COLS:
        v = block[c].to_numpy(dtype=np.float64)
        auc_raw = float(roc_auc_score(y, v))
        rows.append({
            "feature": c,
            "group": group_of[c],
            "shift_decision": shift.loc[c, "decision"] if shift is not None
            and c in shift.index else "",
            "auc_alone": round(max(auc_raw, 1.0 - auc_raw), 6),
            "auc_raw": round(auc_raw, 6),
            "model_role": MODEL_ROLE[c],
            "transform": ("per-sea/per-fold rank or robust-z; never raw"
                          if MODEL_ROLE[c] == "RELATIVISE_ALL"
                          else "clip to [0,1] then per-sea rank; diagnostic/weak side input"),
            "never_model_input": "split,domain (sea keys only)",
        })
    con = pd.DataFrame(rows)
    con.loc[len(con)] = {
        "feature": "split,domain", "group": "key", "shift_decision": "",
        "auc_alone": np.nan, "auc_raw": np.nan, "model_role": "KEY_NEVER_INPUT",
        "transform": "used only to fit the relativisation",
        "never_model_input": "yes",
    }
    con.to_csv(CONTRACT_CSV, index=False, float_format="%.6f")
    return con


# ------------------------------------------------------------------- block-level diagnostic
def block_adversarial_auc(
    rel: pd.DataFrame,
    block: pd.DataFrame,
    *,
    method: str = "rank",
    seed: int = SEED,
    n_splits: int = 5,
) -> dict:
    """Seeded, label-free 5-fold adversarial AS-vs-BB AUC of the *transformed* block.

    The target is the label-free sea `domain` (a diagnostic-only key, never a model input).
    `rel` must be the output of `relativise_group8` (already per-sea / per-fold fitted).
    """
    X = rel[model_input_columns(rel)].to_numpy(dtype=np.float64)
    y = (block["domain"] == "AS").to_numpy().astype(int)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    clf = HistGradientBoostingClassifier(max_iter=120, learning_rate=0.08, random_state=seed)
    aucs = []
    for tr, va in skf.split(X, y):
        clf.fit(X[tr], y[tr])
        aucs.append(float(roc_auc_score(y[va], clf.predict_proba(X[va])[:, 1])))
    return {"method": method, "auc_mean": float(np.mean(aucs)),
            "auc_std": float(np.std(aucs)), "folds": aucs}


# ------------------------------------------------------------------------------ CLI
def _p(msg: str = "") -> None:
    print(msg, flush=True)


def main(argv: list[str]) -> int:
    write = "--write" in argv
    write_contract_csv = write or "--write-contract" in argv
    if not BLOCK_PARQUET.exists():
        _p(f"missing {BLOCK_PARQUET.relative_to(REPO)}")
        return 1
    block = pd.read_parquet(BLOCK_PARQUET)
    folds = pd.read_csv(FOLDS_CSV).set_index("ship_id")["fold"]
    _p("=" * 78)
    _p("GROUP8 W2 — label-free per-sea / per-fold relativisation diagnostic")
    _p("=" * 78)
    _p(f"block: {block.shape}  md5={hashlib.md5(BLOCK_PARQUET.read_bytes()).hexdigest()}")
    _p(f"features: {len(RELATIVISE_ALL_COLS)} RELATIVISE_ALL "
       f"(24 emb + 3 recon) + {len(AUX_COLS)} AUXILIARY; split/domain are NEVER model inputs")
    _p(f"AS ships={int((block['domain']=='AS').sum()):,}  "
       f"BB ships={int((block['domain']=='BB').sum()):,}")

    # raw block baseline (no transform) — for comparison only; same column naming as the
    # relativised frame so `model_input_columns` resolves it.
    raw = pd.DataFrame({"ship_id": block["ship_id"]})
    for c in RELATIVISE_ALL_COLS + AUX_COLS:
        raw[c + SUFFIX] = block[c].to_numpy(dtype=np.float64)
    raw_auc = block_adversarial_auc(raw, block, method="raw")
    _p(f"\nraw (un-relativised)  adversarial AS-vs-BB AUC: {raw_auc['auc_mean']:.4f} "
       f"+/- {raw_auc['auc_std']:.4f}")

    results = {"raw": raw_auc}
    for method in ("rank", "z"):
        rel = relativise_group8(block, folds, method=method)
        diag = block_adversarial_auc(rel, block, method=method)
        results[method] = diag
        n_nan = int(rel[model_input_columns(rel)].isna().sum().sum())
        _p(f"{method:5s} relativised      adversarial AS-vs-BB AUC: {diag['auc_mean']:.4f} "
           f"+/- {diag['auc_std']:.4f}   folds="
           f"{[round(a, 4) for a in diag['folds']]}  (NaN={n_nan})")
        if method == "z":
            # sanity: bounded range of the transformed block
            vals = rel[model_input_columns(rel)].to_numpy()
            _p(f"      transformed range=[{np.nanmin(vals):.3f}, {np.nanmax(vals):.3f}]  "
               f"(z is unbounded by design; no +-inf: {np.isfinite(vals).all()})")
        if write and method == "rank":
            rel.to_parquet(REL_PARQUET, index=False)
            _p(f"      wrote {REL_PARQUET.relative_to(REPO)}  "
               f"({len(rel)} x {len(rel.columns)})")

    if write_contract_csv:
        con = write_contract(block)
        _p(f"wrote {CONTRACT_CSV.relative_to(REPO)}  rows={len(con)}  "
           f"(RELATIVISE_ALL {int((con.model_role=='RELATIVISE_ALL').sum())}, "
           f"AUXILIARY {int((con.model_role=='AUXILIARY').sum())}, "
           f"never-input {int((con.model_role=='KEY_NEVER_INPUT').sum())})")

    rank_auc = results["rank"]["auc_mean"]
    _p("")
    _p(f"residual AS-vs-BB AUC after per-sea/per-fold rank relativisation of ALL "
       f"RELATIVISE_ALL features: {rank_auc:.4f}")
    if rank_auc > 0.90:
        _p("  => STILL HIGH: univariate relativisation does not close the multivariate sea gap.")
        _p("     Required downstream discipline: OOD / leave-one-region-out validation only "
           "(work/reports/c1_folds_region.csv) and never AS-internal CV as a proxy for BB.")
    else:
        _p("  => residual sea separability materially reduced; still validate on OOD folds.")

    DIAG_MD.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# GROUP8 W2 — relativisation diagnostic (label-free)",
        "",
        "Seeded 5-fold adversarial AS-vs-BB AUC over the learned block, before vs after "
        "per-sea / per-fold relativisation (`work/scripts/group8_transform.py`, "
        f"SEED={SEED}).",
        "",
        "| block variant | adversarial AUC | folds |",
        "|---|---|---|",
    ]
    for name, d in results.items():
        lines.append(f"| {name} | {d['auc_mean']:.4f} ± {d['auc_std']:.4f} | "
                     f"{[round(a, 4) for a in d['folds']]} |")
    lines += [
        "",
        f"Residual AUC after `rank` relativisation: **{rank_auc:.4f}**. "
        + ("This is still high — the sea gap is **multivariate**; downstream models must use "
           "OOD / grouped (leave-one-region-out) validation, not AS-internal CV."
           if rank_auc > 0.90 else
           "Materially reduced; still validate on OOD folds."),
        "",
        "Contract enforced by this module:",
        "- embeddings + reconstruction errors → **RELATIVISE_ALL** (never used raw);",
        "- `ptype_*` / `type_discrepancy` → **AUXILIARY** (clipped to [0,1] then ranked; "
        "diagnostic);",
        "- `split` / `domain` → **NEVER model inputs** (dropped by `relativise_group8`).",
    ]
    DIAG_MD.write_text("\n".join(lines) + "\n")
    _p(f"\nwrote {DIAG_MD.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
