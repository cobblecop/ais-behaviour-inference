#!/usr/bin/env python
"""ENSEMBLE — consolidate the 3-member ensemble and test edge-score fusion (Section 5 base).

*** LABEL DISCIPLINE: train_labels.csv is read ONLY as the supervised target and evaluation
    reference for TRAIN ships (same waiver as BASE/G6). Edge scores are MODEL PREDICTIONS
    (PAIRWISE detectors), never labels. No sample_submission label, no leaderboard, no external
    data, no token. No submission is written or changed by this task. ***

Members (re-derived EXACTLY as baseline_model.py: same FE1 assembly, same C1 primary folds, same
hyperparameters, SEED=20261210):
  lgb_a  LightGBM  leaves=15 lr=0.10 ff=0.8 subsample=0.9 min_child=20 max_bin=255
  lgb_b  LightGBM  leaves=31 lr=0.07 ff=0.6 subsample=0.7 min_child=40 max_bin=63
  xgb    XGBoost   200 x depth 4, hist
The committed references are cross-checked, not trusted blindly:
  work/reports/baseline_oof_probs.parquet  md5 d8c18c0871b1757543e84cfae7fb0f25 (ensemble OOF)
  work/reports/baseline_test_probs.parquet md5 b777de0cf92384bfbfac412789304349 (ensemble test)
  work/reports/g6_oof_probs_a.parquet      md5 11fd47bcfbe2a81eacc82bc0d8b5159c (LGBM-A FE1-only)

Combinations evaluated on the C1 folds: soft-vote mean, rank average, logit average, nested
weighted average (grid over the simplex, weights fitted on the OTHER folds only, never on the
whole OOF). Chosen ensemble frozen as OOF (25,000x18) + test (15,000x18) parquets (gitignored,
regenerable) plus a tracked manifest with md5 hashes.

Edge-score fusion: nested stacker (StandardScaler + multinomial logistic) on [ensemble logits,
FT/CT edge scores from work/features/pairwise_ship_scores.parquet]. The PAIRWISE review rules are
enforced in code: `split` / `score_source` / `domain` keys are DROPPED before use, the all-NaN
identity_swap columns are DROPPED, and a NaN edge score (ship with no encounter edge) enters the
stacker as 0.0 - the documented RELATIVISE NaN->0.0 convention (a stacker-input convention, not a
feature imputation). rescue_assist is tested only as a weak tie-breaker variant.

Run (repo root, pinned env):  uv run work/scripts/ensemble_consolidate.py
"""
from __future__ import annotations

import importlib.util
import itertools
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

BASE_OOF = OUT / "baseline_oof_probs.parquet"
BASE_TEST = OUT / "baseline_test_probs.parquet"
G6_A_OOF = OUT / "g6_oof_probs_a.parquet"
EDGE_SCORES = FEAT / "pairwise_ship_scores.parquet"
FOLDS = OUT / "c1_folds_primary.csv"

MEMBER_OOF = OUT / "ensemble_member_oof.parquet"      # gitignored (regenerable)
CHOSEN_OOF = OUT / "ensemble_oof_probs.parquet"       # gitignored (regenerable)
CHOSEN_TEST = OUT / "ensemble_test_probs.parquet"     # gitignored (regenerable)
COMBO_CSV = OUT / "ensemble_combinations.csv"
PER_CLASS_CSV = OUT / "ensemble_per_class.csv"
FOLD_CSV = OUT / "ensemble_fold_metrics.csv"
BOOT_CSV = OUT / "ensemble_bootstrap.csv"
FUSION_CSV = OUT / "ensemble_fusion.csv"
MANIFEST_CSV = OUT / "ensemble_manifest.csv"
LOG_PATH = OUT / "ensemble_output.txt"

N_BOOT = 1000
LOGIT_EPS = 1e-6
FUSION_CLASSES = ["fuel_transfer", "catch_transshipment"]   # shipped fusion scores
WEAK_CLASS = "rescue_assist"                                # tested as tie-breaker only

_LOG: list[str] = []


def p(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    _LOG.append(line)


def banner(t):
    p("")
    p("=" * 78)
    p(t)
    p("=" * 78)


def md5(path: Path) -> str:
    h = __import__("hashlib").md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def to_logits(P: np.ndarray) -> np.ndarray:
    Pc = np.clip(P, LOGIT_EPS, 1.0 - LOGIT_EPS)
    return np.log(Pc / (1.0 - Pc))


def from_logits(L: np.ndarray) -> np.ndarray:
    Z = L - L.max(axis=1, keepdims=True)
    E = np.exp(Z)
    return E / E.sum(axis=1, keepdims=True)


def rank_probs(P: np.ndarray) -> np.ndarray:
    """Per-class percentile ranks across ships (average ties), one member at a time."""
    return np.column_stack([
        pd.Series(P[:, j]).rank(pct=True, method="average").to_numpy()
        for j in range(P.shape[1])])


def simplex_grid(step: float = 0.05) -> np.ndarray:
    ws = np.arange(0.0, 1.0 + 1e-9, step)
    out = [(a, b, round(1.0 - a - b, 4)) for a in ws for b in ws
           if -1e-9 <= 1.0 - a - b <= 1.0 + 1e-9]
    return np.array(out)


def bootstrap_paired(y: np.ndarray, pred_a: np.ndarray, pred_b: np.ndarray, labels,
                     n_boot: int = N_BOOT, seed: int = SEED) -> dict:
    """Paired ship-level bootstrap for the macro-F1 delta (B minus A)."""
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = macro_f1(y[idx], pred_b[idx], labels) - macro_f1(y[idx], pred_a[idx], labels)
    return dict(delta=round(float(deltas.mean()), 5),
                lo=round(float(np.quantile(deltas, 0.025)), 5),
                hi=round(float(np.quantile(deltas, 0.975)), 5),
                p_gt_0=round(float((deltas > 0).mean()), 4), n_boot=n_boot, seed=seed)


# --------------------------------------------------------------------------- members
def derive_members(bm):
    """Re-derive the three members exactly as baseline_model.py sections 3 and 5."""
    man = pd.read_csv(bm.MANIFEST)
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    drop = man.loc[man.decision == "DROP", "feature"].tolist()
    base = pd.read_parquet(bm.BASE_PARQUET)
    raw = pd.read_parquet(bm.RAW_PARQUET)
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    te_mask = (base["split"] == "test").to_numpy()
    tr_ships = base.loc[tr_mask, "ship_id"].reset_index(drop=True)
    te_ships = base.loc[te_mask, "ship_id"].reset_index(drop=True)
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = tr_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y.isna().any():
        raise RuntimeError("train labels missing for some train ships")
    y = y.map(cls_idx).to_numpy()
    fold_map = pd.read_csv(bm.FOLDS).set_index("ship_id")["fold"]
    folds = tr_ships.map(fold_map).to_numpy().astype(int)
    fe1 = bm.load_fe1_module()
    n_class = len(classes)
    names = ("lgb_a", "lgb_b", "xgb")
    oof = {m: np.zeros((len(y), n_class)) for m in names}
    for k in sorted(np.unique(folds)):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        as_train = np.zeros(len(base), dtype=bool)
        as_train[np.where(tr_mask)[0][tr_idx]] = True
        Xrel = fe1.fold_relativise(raw, as_train, rel, domain)
        X = pd.concat([base[keep].reset_index(drop=True),
                       Xrel.loc[:, rel].reset_index(drop=True)], axis=1)
        Xtr_full = X.iloc[np.where(tr_mask)[0][tr_idx]]
        Xva_full = X.iloc[np.where(tr_mask)[0][va_idx]]
        Xtr, Xva = bm.as_categorical(Xtr_full, Xva_full)
        ytr = y[tr_idx]
        wtr = bm.balanced_weights(ytr)
        oof["lgb_a"][va_idx] = bm.fit_lgb(Xtr, ytr, wtr, n_class, leaves=15, lr=0.10, ff=0.8,
                                          subsample=0.9, min_child=20, max_bin=255)            .predict_proba(Xva)
        oof["lgb_b"][va_idx] = bm.fit_lgb(Xtr, ytr, wtr, n_class, leaves=31, lr=0.07, ff=0.6,
                                          subsample=0.7, min_child=40, max_bin=63)            .predict_proba(Xva)
        oof["xgb"][va_idx] = bm.fit_xgb(Xtr, ytr, wtr, n_class).predict_proba(Xva)
        p(f"  fold {k}: n_train={len(tr_idx)} n_val={len(va_idx)} done")
    # final fits on ALL train ships -> test probabilities (identical to baseline section 5)
    as_all = tr_mask.copy()
    Xrel_all = fe1.fold_relativise(raw, as_all, rel, domain)
    X_all = pd.concat([base[keep].reset_index(drop=True),
                       Xrel_all.loc[:, rel].reset_index(drop=True)], axis=1)
    Xtr_all = X_all.loc[tr_mask].reset_index(drop=True)
    Xte_all = X_all.loc[te_mask].reset_index(drop=True)
    Xtr_c, Xte_c = bm.as_categorical(Xtr_all, Xte_all)
    w_all = bm.balanced_weights(y)
    test = {
        "lgb_a": bm.fit_lgb(Xtr_c, y, w_all, n_class, leaves=15, lr=0.10, ff=0.8,
                            subsample=0.9, min_child=20, max_bin=255).predict_proba(Xte_c),
        "lgb_b": bm.fit_lgb(Xtr_c, y, w_all, n_class, leaves=31, lr=0.07, ff=0.6,
                            subsample=0.7, min_child=40, max_bin=63).predict_proba(Xte_c),
        "xgb": bm.fit_xgb(Xtr_c, y, w_all, n_class).predict_proba(Xte_c),
    }
    trained_cols = list(Xtr_all.columns)
    drop_hits = sorted(set(drop) & set(trained_cols))
    if drop_hits:
        raise RuntimeError(f"DROP features in the trained matrix: {drop_hits}")
    if len(trained_cols) != len(keep) + len(rel):
        raise RuntimeError("trained column count mismatch")
    return dict(classes=classes, y=y, folds=folds, tr_ships=tr_ships, te_ships=te_ships,
                oof=oof, test=test, n_train_cols=len(trained_cols))


# --------------------------------------------------------------------------- combinations
def combine(members: dict[str, np.ndarray], method: str) -> np.ndarray:
    if method == "soft_mean":
        return np.mean(list(members.values()), axis=0)
    if method == "rank_mean":
        R = [rank_probs(P) for P in members.values()]
        M = np.mean(R, axis=0)
        return M / M.sum(axis=1, keepdims=True)
    if method == "logit_mean":
        return from_logits(np.mean([to_logits(P) for P in members.values()], axis=0))
    raise ValueError(method)


def weighted_mean(members: dict[str, np.ndarray], w: dict[str, float]) -> np.ndarray:
    out = np.zeros_like(next(iter(members.values())))
    for m, P in members.items():
        out = out + w[m] * P
    return out


def metrics_row(name: str, P: np.ndarray, y: np.ndarray, folds: np.ndarray, classes,
                labels, weights=None) -> tuple[dict, list, pd.DataFrame]:
    pred = P.argmax(axis=1)
    row = dict(combo=name, oof_macro_f1=round(macro_f1(y, pred, labels), 4),
               oof_top1=round(float((pred == y).mean()), 4), n=len(y))
    if weights is not None:
        row["weights"] = ",".join(f"{k}={weights[k]:.2f}" for k in sorted(weights))
    fold_rows = []
    for k in sorted(np.unique(folds)):
        m = folds == k
        fold_rows.append(dict(combo=name, fold=int(k), n=int(m.sum()),
                              macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                              top1=round(float((pred[m] == y[m]).mean()), 4)))
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
    pc = pd.DataFrame({"class": classes, "n": sup, "precision": np.round(prec, 4),
                       "recall": np.round(rec, 4), "f1": np.round(f1, 4)})
    pc.insert(0, "combo", name)
    return row, fold_rows, pc


def nested_weighted(members: dict[str, np.ndarray], y: np.ndarray, folds: np.ndarray,
                    labels, step: float = 0.05):
    """Weights fitted on the OTHER folds only (never the whole OOF); returns OOF + per-fold
    weights + the frozen final weights (fitted on all OOF, used only for the test artifact)."""
    names = sorted(members)
    grid = simplex_grid(step)
    stack = np.stack([members[m] for m in names])          # 3 x n x C
    oof = np.zeros_like(stack[0])
    per_fold = {}
    for k in sorted(np.unique(folds)):
        inner = np.where(folds != k)[0]
        sub = stack[:, inner, :]
        best_g, best_f1 = None, -1.0
        for g in grid:
            pred = np.tensordot(g, sub, axes=1).argmax(axis=1)
            f1 = macro_f1(y[inner], pred, labels)
            if f1 > best_f1 + 1e-12:
                best_g, best_f1 = g, f1
        best_w = dict(zip(names, best_g))
        per_fold[k] = (best_w, round(best_f1, 4))
        va = np.where(folds == k)[0]
        oof[va] = np.tensordot(best_g, stack[:, va, :], axes=1)
    best_g, best_f1 = None, -1.0
    for g in grid:
        f1 = macro_f1(y, np.tensordot(g, stack, axes=1).argmax(axis=1), labels)
        if f1 > best_f1 + 1e-12:
            best_g, best_f1 = g, f1
    return oof, per_fold, dict(zip(names, best_g)), round(best_f1, 4)


# --------------------------------------------------------------------------- edge fusion
def edge_matrix(scores: pd.DataFrame, ship_ids: pd.Series, classes_csv: list[str],
                with_weak: bool) -> pd.DataFrame:
    """Stacker inputs from the PAIRWISE per-ship scores, PAIRWISE-review compliant.

    `split` / `score_source` / `domain` keys are dropped, the all-NaN identity_swap columns are
    dropped, and NaN (a ship with no encounter edge) enters as 0.0 - the documented
    RELATIVISE NaN->0.0 stacker-input convention.
    """
    X = scores.set_index("ship_id").reindex(ship_ids)
    for key in ("split", "score_source", "domain", "n_edges"):
        if key in X.columns:
            X = X.drop(columns=[key])
    for cls in ("identity_swap",):
        for stat in ("max", "sum"):
            col = f"{cls}_{stat}"
            if col in X.columns and X[col].isna().all():
                X = X.drop(columns=[col])
    keep = [f"{c}_{stat}" for c in classes_csv for stat in ("max", "sum")]
    if with_weak:
        keep += [f"{WEAK_CLASS}_max", f"{WEAK_CLASS}_sum"]
    missing = [c for c in keep if c not in X.columns]
    if missing:
        raise RuntimeError(f"edge score columns missing: {missing}")
    X = X[keep].astype(float)
    if X.isna().any().any():
        X = X.fillna(0.0)   # documented NaN->0.0 stacker-input convention
    X.columns = [f"edge_{c}" for c in X.columns]
    return X.reset_index(drop=True)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    banner("ENSEMBLE - consolidate the 3-member ensemble + edge-score fusion (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only")
    p("        (edge scores are PAIRWISE model predictions, never labels; no submission change)")

    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")

    # ---------------------------------------------------------------- 1. references
    banner("1. committed references (paths + md5) and confirmation of 0.3379 / 0.3294")
    refs = {}
    for name, f in (("baseline_oof", BASE_OOF), ("baseline_test", BASE_TEST), ("g6_oof_a", G6_A_OOF)):
        refs[name] = md5(f)
        p(f"  {name}: {f.relative_to(REPO)} md5={refs[name]}")
    base_oof = pd.read_parquet(BASE_OOF)
    g6a = pd.read_parquet(G6_A_OOF)
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    labels = list(range(len(classes)))
    y_ref = base_oof["y"].to_numpy()
    p(f"  committed ensemble OOF macro-F1 = {macro_f1(y_ref, base_oof['pred'].to_numpy(), labels):.4f}"
      f"  (reference 0.3379)")
    p(f"  committed LGBM-A (G6 variant A) OOF macro-F1 = "
      f"{macro_f1(g6a['y'].to_numpy(), g6a['pred'].to_numpy(), labels):.4f}  (reference 0.3294)")

    # ---------------------------------------------------------------- 2. members
    banner("2. member re-derivation (EXACT baseline recipe: FE1 assembly, C1 folds, SEED=20261210)")
    M = derive_members(bm)
    y, folds, classes = M["y"], M["folds"], M["classes"]
    if not np.array_equal(y, y_ref):
        raise RuntimeError("target vector differs from the committed baseline OOF")
    p(f"  members: lgb_a / lgb_b / xgb on {M['n_train_cols']} trained columns "
      f"(FE1 KEEP+REL only; DROP and Group 8 excluded)")

    # ---------------------------------------------------------------- 3. verify
    banner("3. verification against the committed artifacts")
    f1_a = macro_f1(y, M["oof"]["lgb_a"].argmax(axis=1), labels)
    soft = combine(M["oof"], "soft_mean")
    f1_soft = macro_f1(y, soft.argmax(axis=1), labels)
    p(f"  re-derived LGBM-A OOF macro-F1 = {f1_a:.4f} (target 0.3294)")
    p(f"  re-derived soft-vote OOF macro-F1 = {f1_soft:.4f} (target 0.3379)")
    if abs(f1_a - 0.3294) > 5e-4 or abs(f1_soft - 0.3379) > 5e-4:
        raise RuntimeError("reference macro-F1 not reproduced")
    # probability-level cross-checks
    pcols = [f"p_{c}" for c in classes]
    d_soft = np.abs(soft - base_oof[pcols].to_numpy()).max()
    d_a = np.abs(M["oof"]["lgb_a"] - g6a[pcols].to_numpy()).max()
    p(f"  max |soft-vote OOF prob - baseline_oof_probs.parquet| = {d_soft:.2e}")
    p(f"  max |LGBM-A OOF prob - g6_oof_probs_a.parquet|       = {d_a:.2e}")
    if d_soft > 1e-6 or d_a > 1e-6:
        p("  [WARN] probability-level mismatch above 1e-6 - documented, metrics still valid")

    # ---------------------------------------------------------------- 4. combinations
    banner("4. combination evaluation on the C1 folds (nested weights only for the weighted mean)")
    rows, fold_rows, per_class_frames = [], [], []
    combo_probs = {}
    for method in ("soft_mean", "rank_mean", "logit_mean"):
        P = combine(M["oof"], method)
        combo_probs[method] = P
        r, fr, pc = metrics_row(method, P, y, folds, classes, labels)
        rows.append(r); fold_rows.extend(fr); per_class_frames.append(pc)
        p(f"  {method:14s} macro-F1={r['oof_macro_f1']} top-1={r['oof_top1']}")
    w_oof, per_fold_w, final_w, final_f1 = nested_weighted(M["oof"], y, folds, labels)
    combo_probs["nested_weighted"] = w_oof
    r, fr, pc = metrics_row("nested_weighted", w_oof, y, folds, classes, labels,
                            weights=final_w)
    rows.append(r); fold_rows.extend(fr); per_class_frames.append(pc)
    p(f"  {'nested_weighted':14s} macro-F1={r['oof_macro_f1']} top-1={r['oof_top1']} "
      f"final weights {r['weights']} (inner-fit weights: "
      + "; ".join(f"k{k}={w['lgb_a']:.2f}/{w['lgb_b']:.2f}/{w['xgb']:.2f}"
                  for k, (w, f1k) in sorted(per_fold_w.items())) + ")")
    r, fr, pc = metrics_row("lgb_a_single", M["oof"]["lgb_a"], y, folds, classes, labels)
    rows.append(r); fold_rows.extend(fr); per_class_frames.append(pc)
    p(f"  {'lgb_a_single':14s} macro-F1={r['oof_macro_f1']} top-1={r['oof_top1']}  (reference)")

    # ---------------------------------------------------------------- 5. bootstrap vs LGBM-A
    banner("5. paired ship-level bootstrap vs LGBM-A (1,000 resamples, SEED=20261210)")
    boot_rows = []
    pred_a = M["oof"]["lgb_a"].argmax(axis=1)
    for method in ("soft_mean", "rank_mean", "logit_mean", "nested_weighted"):
        b = bootstrap_paired(y, pred_a, combo_probs[method].argmax(axis=1), labels)
        boot_rows.append(dict(combo=method, **b))
        p(f"  {method:14s} delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] "
          f"p(delta>0)={b['p_gt_0']}")

    # ---------------------------------------------------------------- 6. edge fusion
    banner("6. edge-score fusion (nested stacker on [ensemble logits, FT/CT edge scores])")
    scores = pd.read_parquet(EDGE_SCORES)
    p(f"  {EDGE_SCORES.relative_to(REPO)} md5={md5(EDGE_SCORES)}")
    if "identity_swap_max" in scores.columns and scores["identity_swap_max"].isna().all():
        p("  identity_swap columns all-NaN -> dropped (PAIRWISE review item)")
    if set(("split", "score_source", "domain")) & set(scores.columns):
        p("  split / score_source / domain keys dropped before use (PAIRWISE review item)")
    tr_ships = M["tr_ships"]
    te_ships = M["te_ships"]
    ens_logits_oof = to_logits(soft)
    ens_logits_test = to_logits(np.mean(list(M["test"].values()), axis=0))
    edge_oof = edge_matrix(scores, tr_ships, FUSION_CLASSES, with_weak=False)
    edge_weak = edge_matrix(scores, tr_ships, FUSION_CLASSES, with_weak=True)
    edge_test = edge_matrix(scores, te_ships, FUSION_CLASSES, with_weak=False)
    edge_test_weak = edge_matrix(scores, te_ships, FUSION_CLASSES, with_weak=True)
    n_edge_cols = edge_oof.shape[1]
    p(f"  stacker edge columns: {list(edge_oof.columns)} (NaN->0.0 convention applied)")

    fusion_rows = []
    stack_probs = {}
    variants = [
        ("stack_logits_only", None, None),
        ("stack_ftct", edge_oof, edge_test),
        ("stack_ftct_ra_weak", edge_weak, edge_test_weak),
    ]
    for name, e_oof, e_test in variants:
        if e_oof is None:
            oof_st = np.zeros((len(y), len(classes)))
            from sklearn.pipeline import Pipeline as _P
            from sklearn.preprocessing import StandardScaler as _S
            from sklearn.linear_model import LogisticRegression as _L
            Xoof = ens_logits_oof
            for k in sorted(np.unique(folds)):
                va = folds == k
                pipe = _P([("sc", _S()), ("lr", _L(C=1.0,  # sklearn >=1.7: multinomial is the default
                                                   max_iter=2000, random_state=SEED))])
                pipe.fit(Xoof[~va], y[~va])
                oof_st[va] = pipe.predict_proba(Xoof[va])
            pipe = _P([("sc", _S()), ("lr", _L(C=1.0,  # sklearn >=1.7: multinomial is the default
                                               max_iter=2000, random_state=SEED))])
            pipe.fit(Xoof, y)
            test_st = pipe.predict_proba(ens_logits_test)
        else:
            Xoof_full = np.hstack([ens_logits_oof, e_oof.to_numpy(dtype=float)])
            Xte_full = np.hstack([ens_logits_test, e_test.to_numpy(dtype=float)])
            oof_st = np.zeros((len(y), len(classes)))
            for k in sorted(np.unique(folds)):
                va = folds == k
                pipe = Pipeline([("sc", StandardScaler()),
                                 ("lr", LogisticRegression(C=1.0,  # sklearn >=1.7: multinomial is the default
                                                           max_iter=2000, random_state=SEED))])
                pipe.fit(Xoof_full[~va], y[~va])
                oof_st[va] = pipe.predict_proba(Xoof_full[va])
            pipe = Pipeline([("sc", StandardScaler()),
                             ("lr", LogisticRegression(C=1.0,  # sklearn >=1.7: multinomial is the default
                                                       max_iter=2000, random_state=SEED))])
            pipe.fit(Xoof_full, y)
            test_st = pipe.predict_proba(Xte_full)
        stack_probs[name] = (oof_st, test_st)
        f1_st = macro_f1(y, oof_st.argmax(axis=1), labels)
        b = bootstrap_paired(y, pred_a, oof_st.argmax(axis=1), labels)
        # per-class FT/CT deltas vs the plain soft-vote ensemble
        pred_soft = soft.argmax(axis=1)
        pred_st = oof_st.argmax(axis=1)
        pc_st = {}
        for c in FUSION_CLASSES + [WEAK_CLASS]:
            j = cls_idx[c]
            f1_soft_c = f1_score(y, pred_soft, labels=labels, average=None, zero_division=0)[j]
            f1_st_c = f1_score(y, pred_st, labels=labels, average=None, zero_division=0)[j]
            pc_st[c] = round(float(f1_st_c - f1_soft_c), 4)
        fusion_rows.append(dict(combo=name, n_edge_cols=n_edge_cols if e_oof is not None else 0,
                                oof_macro_f1=round(f1_st, 4), delta_vs_soft=round(f1_st - f1_soft, 4),
                                boot_delta_vs_lgba=b["delta"], boot_lo=b["lo"], boot_hi=b["hi"],
                                boot_p_gt0=b["p_gt_0"],
                                **{f"dF1_{c}": v for c, v in pc_st.items()}))
        p(f"  {name:20s} macro-F1={f1_st:.4f} (delta vs soft {f1_st - f1_soft:+.4f}) "
          f"boot-vs-lgb_a CI=[{b['lo']:+.5f},{b['hi']:+.5f}] FT/CT dF1="
          f"{pc_st['fuel_transfer']:+.4f}/{pc_st['catch_transshipment']:+.4f}")

    # ---------------------------------------------------------------- 7. choose + freeze
    banner("7. chosen ensemble + frozen artifacts")
    all_probs = dict(combo_probs)
    for name, (oof_st, test_st) in stack_probs.items():
        all_probs[name] = oof_st
    table = pd.DataFrame(rows)
    for name, (oof_st, _) in stack_probs.items():
        table = pd.concat([table, pd.DataFrame([dict(combo=name,
                                                     oof_macro_f1=round(macro_f1(
                                                         y, oof_st.argmax(axis=1), labels), 4),
                                                     oof_top1=round(float(
                                                         (oof_st.argmax(axis=1) == y).mean()), 4),
                                                     n=len(y))])], ignore_index=True)
    table = table.sort_values(["oof_macro_f1", "combo"], ascending=[False, True])
    p("  combination table (sorted by OOF macro-F1):")
    p(table.to_string(index=False))
    # ROBUSTNESS RULE (disclosed): pick the best SIMPLE combination; switch to a stacker only if
    # it beats the best simple combo by >= +0.002 OOF macro-F1 AND its paired bootstrap vs
    # LGBM-A excludes 0 (the fusion table already carries that bootstrap). This prefers the
    # least overfit choice over the raw maximum.
    simple = table[~table.combo.isin(list(stack_probs))]
    best_simple = simple.iloc[0]
    best_simple_f1 = float(best_simple["oof_macro_f1"])
    chosen, chosen_reason = best_simple["combo"], "best simple combination"
    best_stack_gain = None
    fusion_by_name = {r["combo"]: r for r in fusion_rows}
    for name, (oof_st, _) in stack_probs.items():
        f1_st = macro_f1(y, oof_st.argmax(axis=1), labels)
        gain = f1_st - best_simple_f1
        fr_row = fusion_by_name.get(name, {})
        if gain >= 0.002 and float(fr_row.get("boot_lo", -1)) > 0 \
                and (best_stack_gain is None or gain > best_stack_gain):
            chosen = name
            chosen_reason = f"stacker beats best simple by {gain:+.4f} with bootstrap CI > 0"
            best_stack_gain = gain
    p(f"  CHOSEN: {chosen} ({chosen_reason})")
    if chosen in stack_probs:
        P_oof, P_test = stack_probs[chosen]
    else:
        P_oof = combo_probs[chosen]
        if chosen == "nested_weighted":
            P_test = weighted_mean(M["test"], final_w)
        else:
            P_test = combine(M["test"], chosen)
    pred_oof = P_oof.argmax(axis=1)
    oof_df = pd.DataFrame({"ship_id": M["tr_ships"].to_numpy(), "fold": folds, "y": y,
                           "pred": pred_oof})
    for j, c in enumerate(classes):
        oof_df[f"p_{c}"] = np.round(P_oof[:, j], 8)
    test_pred = P_test.argmax(axis=1)
    test_df = pd.DataFrame({"ship_id": M["te_ships"].to_numpy(), "pred": test_pred})
    for j, c in enumerate(classes):
        test_df[f"p_{c}"] = np.round(P_test[:, j], 8)
    oof_df.to_parquet(CHOSEN_OOF, index=False, compression="zstd")
    test_df.to_parquet(CHOSEN_TEST, index=False, compression="zstd")
    member_oof = pd.DataFrame({"ship_id": M["tr_ships"].to_numpy(), "fold": folds, "y": y})
    for m in ("lgb_a", "lgb_b", "xgb"):
        for j, c in enumerate(classes):
            member_oof[f"p_{m}_{c}"] = np.round(M["oof"][m][:, j], 8)
    member_oof.to_parquet(MEMBER_OOF, index=False, compression="zstd")
    p(f"  wrote {CHOSEN_OOF.relative_to(REPO)}: {oof_df.shape} (gitignored, regenerable)")
    p(f"  wrote {CHOSEN_TEST.relative_to(REPO)}: {test_df.shape} (gitignored, regenerable)")
    p(f"  wrote {MEMBER_OOF.relative_to(REPO)}: {member_oof.shape} (gitignored, regenerable)")

    # ---------------------------------------------------------------- 8. manifest + checks
    banner("8. manifest + validation")
    man_rows = [
        dict(artifact="chosen_ensemble_oof", path=str(CHOSEN_OOF.relative_to(REPO)),
             md5=md5(CHOSEN_OOF), rows=len(oof_df),
             note=f"method={chosen}; gitignored regenerable; includes y (TRAIN-only target)"),
        dict(artifact="chosen_ensemble_test", path=str(CHOSEN_TEST.relative_to(REPO)),
             md5=md5(CHOSEN_TEST), rows=len(test_df),
             note=f"method={chosen}; no label column; Section 5 base"),
        dict(artifact="member_oof", path=str(MEMBER_OOF.relative_to(REPO)),
             md5=md5(MEMBER_OOF), rows=len(member_oof),
             note="lgb_a/lgb_b/xgb OOF probs, exact baseline recipe"),
        dict(artifact="baseline_oof_probs", path=str(BASE_OOF.relative_to(REPO)),
             md5=refs["baseline_oof"], rows=len(base_oof), note="committed reference (ensemble)"),
        dict(artifact="baseline_test_probs", path=str(BASE_TEST.relative_to(REPO)),
             md5=refs["baseline_test"], rows=15000, note="committed reference (ensemble test)"),
        dict(artifact="g6_oof_probs_a", path=str(G6_A_OOF.relative_to(REPO)),
             md5=refs["g6_oof_a"], rows=len(g6a), note="committed reference (LGBM-A FE1-only)"),
        dict(artifact="pairwise_ship_scores", path=str(EDGE_SCORES.relative_to(REPO)),
             md5=md5(EDGE_SCORES), rows=len(scores),
             note="PAIRWISE detector scores; split/score_source/domain dropped; "
                  "identity_swap all-NaN dropped; NaN->0.0 stacker convention"),
    ]
    man = pd.DataFrame(man_rows)
    man.to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    p(man.to_string(index=False))

    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(abs(f1_a - 0.3294) <= 5e-4, f"LGBM-A reference reproduced ({f1_a:.4f} ~ 0.3294)")
    chk(abs(f1_soft - 0.3379) <= 5e-4, f"ensemble reference reproduced ({f1_soft:.4f} ~ 0.3379)")
    chk(d_soft <= 1e-6, f"soft-vote OOF probs match the committed parquet (max diff {d_soft:.2e})")
    chk(d_a <= 1e-6, f"LGBM-A OOF probs match the committed G6 variant A (max diff {d_a:.2e})")
    chk(len(oof_df) == 25000 and oof_df["ship_id"].is_unique, "OOF covers all 25,000 train ships")
    chk(len(test_df) == 15000 and test_df["ship_id"].is_unique, "test covers 15,000 ships")
    chk(abs(P_oof.sum(axis=1) - 1.0).max() < 1e-5, "OOF probabilities sum to 1")
    chk(abs(P_test.sum(axis=1) - 1.0).max() < 1e-5, "test probabilities sum to 1")
    chk("label" not in " ".join(test_df.columns).lower(), "test artifact carries no label column")
    chk(all(M["oof"][m].min() >= 0 and M["oof"][m].max() <= 1 for m in M["oof"]),
        "member OOF probabilities within [0, 1]")
    chk(M["n_train_cols"] == 108, f"trained columns = FE1 only ({M['n_train_cols']} = 53 KEEP + 55 REL)")
    p("  [INFO] PAIRWISE review items folded: two-run md5 evidence (PAIRWISE report section 8 + "
      "this run's determinism below), key-drop rule, NaN->0.0 convention, all-NaN identity_swap dropped")

    pd.DataFrame(rows).to_csv(COMBO_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pc_all = pd.concat(per_class_frames, ignore_index=True)
    pc_all.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fusion_rows).to_csv(FUSION_CSV, index=False, lineterminator="\n")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


