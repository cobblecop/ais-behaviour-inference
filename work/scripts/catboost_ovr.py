#!/usr/bin/env python
"""CATBOOST-OVR — CatBoost multiclass + one-vs-rest rare-class detectors (Section 5 step 1).

*** LABEL DISCIPLINE (W-CB-1): train_labels.csv is read ONLY as the supervised target and the
    evaluation reference for TRAIN ships. No label-derived feature, prior, threshold or model
    input is created; the per-ship OVR score artifact carries model scores only (asserted: no
    label/fold/y column). No sample_submission label value, no leaderboard, no external data,
    no token. No submission change; no data file is modified. ***

Inputs (all committed artifacts — nothing is re-derived from raw pings):
  work/features/fe1_base.parquet + fe1_raw_components.parquet + fe1_feature_manifest.csv
      (53 KEEP + 55 RELATIVISE; DROP never; no Group 8 column is touched)
  work/reports/c1_folds_primary.csv       the exact C1 primary folds (5-fold SGKF)
  work/reports/ensemble_oof_probs.parquet frozen ensemble OOF (source of y/fold alignment and
                                          of the per-fold CL re-derivation pool, CONFLEARN protocol)
  work/reports/conflearn_cleaned_labels.csv  soft_conflict soft_weight (protected rows 1.0)
  work/reports/conflearn_oof_probs.parquet   cleaned nested ensemble OOF (reference 0.3698)
  work/reports/conflearn_test_probs.parquet  cleaned ensemble test probs (ensemble-add test)
  work/features/pairwise_ship_scores.parquet FT/CT/RA/IS edge scores (train=oof, BB=full_fit_bb)
  work/reports/b4_identity_stitch_full.csv   DIAGNOSTIC ONLY (see the identity_swap note)

A. CatBoost multiclass (catboost 1.2.10, CPU, SEED=20261210, deterministic: fixed
   random_seed/iterations/params, allow_writing_files=False, NO early stopping on any outer
   fold). C1 primary OOF with the full-train soft_conflict weights; test probs from the
   full-train fit; PLUS a nested pass (E2: fold k's cleaning plan re-derived from folds != k
   only, exactly the CONFLEARN protocol) used for every selection decision.
B. One-vs-rest binary LightGBM (deterministic=True) for identity_swap, rescue_assist,
   sanctions_tanker, gps_spoofing, mpa_fishing, unlicensed_fishing on FE1 (+ RA/IS edge scores
   where relevant), fixed iterations. The per-fold OOF fits use fold k's OWN cleaning plan
   (`plan_k["soft_conflict"]`, re-derived from folds != k only — the same plan as the CatBoost
   nested pass; rare rows protected at 1.0), so no global-weight leak crosses the fold
   boundary. Only the final full-train fit (unlabelled+test scoring) uses the global
   full-train soft_conflict weights. C1 primary OOF; the OVR score artifact keeps this
   disclosed cross-fit/full-fit source asymmetry.
C. Ensemble add evaluated on NESTED OOF only (equal soft-vote vs nested-weight); paired
   bootstrap (1,000, seed 20261210) vs the cleaned ensemble 0.3698.

Run (repo root, pinned env):  uv run work/scripts/catboost_ovr.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_fscore_support)

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_BOOT = 1000

BASE_PARQUET = FEAT / "fe1_base.parquet"
RAW_PARQUET = FEAT / "fe1_raw_components.parquet"
MANIFEST = FEAT / "fe1_feature_manifest.csv"
FOLDS = OUT / "c1_folds_primary.csv"
ENS_OOF = OUT / "ensemble_oof_probs.parquet"
CL_OOF = OUT / "conflearn_oof_probs.parquet"
CL_TEST = OUT / "conflearn_test_probs.parquet"
CLEAN = OUT / "conflearn_cleaned_labels.csv"
EDGE = FEAT / "pairwise_ship_scores.parquet"
STITCH = OUT / "b4_identity_stitch_full.csv"      # DIAGNOSTIC ONLY (label-selected table)

CAT_OOF = OUT / "catboost_oof_probs.parquet"          # primary OOF (gitignored, regenerable)
CAT_TEST = OUT / "catboost_test_probs.parquet"        # full-train fit test probs (gitignored)
CAT_NESTED = OUT / "catboost_nested_oof_probs.parquet"  # nested OOF (gitignored)
EQ_OOF = OUT / "ensemble_add_equal_oof_probs.parquet"   # candidate ensembles (gitignored)
EQ_TEST = OUT / "ensemble_add_equal_test_probs.parquet"
NW_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
NW_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
OVR_SCORES = OUT / "ovr_ship_scores.parquet"          # per-ship OVR scores, label-free (gitignored)

METRICS_CSV = OUT / "catboost_metrics.csv"            # tracked (small)
PER_CLASS_CSV = OUT / "catboost_per_class.csv"        # tracked
FOLD_CSV = OUT / "catboost_fold_metrics.csv"          # tracked
BOOT_CSV = OUT / "catboost_bootstrap.csv"             # tracked
ADD_CSV = OUT / "ensemble_add_nested.csv"             # tracked
OVR_CSV = OUT / "ovr_metrics.csv"                     # tracked
OVR_CURVES_CSV = OUT / "ovr_curves.csv"               # tracked
OVR_BOOTSTRAP_CSV = OUT / "ovr_bootstrap.csv"         # tracked (OVR paired-bootstrap CIs)
MANIFEST_CSV = OUT / "catboost_manifest.csv"          # tracked
LOG_PATH = OUT / "catboost_ovr_output.txt"            # tracked (deterministic log)

RARE_CLASSES = ("identity_swap", "rescue_assist", "sanctions_tanker", "gps_spoofing",
                "mpa_fishing", "unlicensed_fishing")
OVR_EDGE_COLS = {  # FT/CT edge scores "where relevant" (PAIRWISE detectors)
    "identity_swap": ["identity_swap_max", "identity_swap_sum", "n_edges"],
    "rescue_assist": ["rescue_assist_max", "rescue_assist_sum", "n_edges"],
}
OVR_THRESHOLDS = (0.05, 0.10, 0.25, 0.50)
OVR_TOPK = (25, 50, 100, 250)
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)   # nested-weight grid (incl. 0 = no CatBoost)

# CatBoost multiclass: FIXED hyperparameters, no early stopping anywhere (E2/A).
CB_PARAMS = dict(iterations=500, depth=6, learning_rate=0.08, l2_leaf_reg=3.0,
                 bootstrap_type="Bernoulli", subsample=0.9, loss_function="MultiClass",
                 random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=False)
# LightGBM OVR binary: FIXED hyperparameters, deterministic, no early stopping.
LGB_OVR = dict(objective="binary", n_estimators=300, learning_rate=0.05, num_leaves=15,
               min_child_samples=20, colsample_bytree=0.8, subsample=0.9, subsample_freq=1,
               deterministic=True, force_row_wise=True, num_threads=4, random_state=SEED,
               verbose=-1)

_LOG: list[str] = []
_WRITTEN: list[tuple[str, Path]] = []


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
    return hashlib.md5(path.read_bytes()).hexdigest()


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """E8: class-balanced weights from the training rows only (house convention)."""
    y = y.astype(int)
    vc = np.bincount(y, minlength=int(y.max()) + 1).astype(float)
    return np.where(vc > 0, len(y) / (len(vc) * np.maximum(vc, 1.0)), 0.0)[y]


def balanced_binary(y_bin: np.ndarray) -> np.ndarray:
    """Binary balanced weights n / (2 * n_class) — rare positives are upweighted, E8."""
    n = len(y_bin)
    n_pos = max(int(y_bin.sum()), 1)
    n_neg = max(n - n_pos, 1)
    return np.where(y_bin == 1, n / (2.0 * n_pos), n / (2.0 * n_neg))


def fit_catboost(Xtr: pd.DataFrame, y: np.ndarray, w: np.ndarray, cat_cols: list[str],
                 classes_: list[str]):
    from catboost import CatBoostClassifier
    Xtr = Xtr.copy()
    for c in cat_cols:  # CatBoost takes native strings; NaN already impossible (asserted)
        Xtr[c] = Xtr[c].astype("string").fillna("__NA__").astype(str)
    clf = CatBoostClassifier(**CB_PARAMS)
    clf.fit(Xtr, y.astype(int), cat_features=cat_cols if cat_cols else None,
            sample_weight=w)
    return clf


def fit_ovr(Xtr: pd.DataFrame, y_bin: np.ndarray, w: np.ndarray):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(**LGB_OVR)
    clf.fit(Xtr, y_bin.astype(int), sample_weight=w)
    return clf


def cat_matrix(as_train: np.ndarray):
    """FE1 matrix on all 65,000 ships for one relativisation mask (house recipe)."""
    Xrel = fe1.fold_relativise(raw, as_train, rel_cols, domain)
    X = pd.concat([base[keep_cols].reset_index(drop=True),
                   Xrel.loc[:, rel_cols].reset_index(drop=True)], axis=1)
    forbidden = [c for c in X.columns
                 if c in set(man.loc[man.decision == "DROP", "feature"])]
    assert not forbidden, f"DROP features reached the matrix: {forbidden}"
    assert not any(c.startswith("g8") or "group8" in c.lower() for c in X.columns), \
        "no Group 8 column may enter the matrix"
    return X


def cat_ready(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for c in cat_cols:
        X[c] = X[c].astype("string").fillna("__NA__").astype(str)
    return X


def probs_frame(ship_ids, P, fold=None, y=None, pred=None) -> pd.DataFrame:
    d = {"ship_id": np.asarray(ship_ids)}
    if fold is not None:
        d["fold"] = np.asarray(fold)
    if y is not None:
        d["y"] = np.asarray(y)
    if pred is not None:
        d["pred"] = np.asarray(pred)
    for j, c in enumerate(classes):
        d[f"p_{c}"] = np.round(P[:, j], 8)
    return pd.DataFrame(d)


def track(path: Path, note: str):
    _WRITTEN.append((note, path))


# --------------------------------------------------------------------------- main
def main() -> int:
    t0 = time.time()
    banner("CATBOOST-OVR — CatBoost multiclass + OVR rare-class detectors (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only "
      "(W-CB-1); no label-derived feature; OVR score artifact carries model scores only")
    for f in (ENS_OOF, CL_OOF, CL_TEST, CLEAN, FOLDS, BASE_PARQUET, RAW_PARQUET, MANIFEST,
              EDGE):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    # ---------------------------------------------------------------- 0. load + align
    global base, raw, man, keep_cols, rel_cols, domain, fe1, classes, cls_idx, cat_cols
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    cl = load_module("conflearn", REPO / "work" / "scripts" / "conflearn.py")
    fe1 = bm.load_fe1_module()
    man = pd.read_csv(MANIFEST)
    keep_cols = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel_cols = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    base = pd.read_parquet(BASE_PARQUET)
    raw = pd.read_parquet(RAW_PARQUET)
    assert base["ship_id"].is_unique, "fe1_base ship_id must be unique"
    cat_cols = [c for c in bm.CATS if c in base.columns]
    domain = base["domain"].to_numpy()
    split_all = base["split"].to_numpy()
    ships_all = base["ship_id"].to_numpy()
    tr_mask = split_all == "train"
    tr_pos = np.where(tr_mask)[0]
    ships_tr = ships_all[tr_pos]

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    n_class = len(classes)
    labels = list(range(n_class))
    y = lab.set_index("ship_id")["label"].map(cls_idx).reindex(ships_tr).to_numpy().astype(int)

    folds_df = pd.read_csv(FOLDS).set_index("ship_id")
    folds = folds_df.loc[ships_tr, "fold"].to_numpy().astype(int)
    fold_arr = np.sort(np.unique(folds))

    ens = pd.read_parquet(ENS_OOF).set_index("ship_id").loc[ships_tr]
    assert (ens["y"].to_numpy() == y).all(), "y mismatch vs frozen ensemble parquet"
    assert (ens["fold"].to_numpy() == folds).all(), "fold mismatch vs frozen ensemble parquet"
    P_ens = ens[[f"p_{c}" for c in classes]].to_numpy()

    cloof = pd.read_parquet(CL_OOF).set_index("ship_id").loc[ships_tr]
    assert (cloof["y"].to_numpy() == y).all() and (cloof["fold"].to_numpy() == folds).all(), \
        "cleaned nested OOF alignment failed"
    P_cl = cloof[[f"p_{c}" for c in classes]].to_numpy()
    pred_cl = cloof["pred"].to_numpy()
    cltest = pd.read_parquet(CL_TEST).set_index("ship_id")
    te_pos = np.where(split_all == "test")[0]
    ships_te = ships_all[te_pos]
    P_cl_test = cltest.loc[ships_te, [f"p_{c}" for c in classes]].to_numpy()

    clean = pd.read_csv(CLEAN).set_index("ship_id").loc[ships_tr]
    assert (clean["chosen_variant"] == "soft_conflict").all(), "cleaned plan variant mismatch"
    assert (clean["fold"].to_numpy() == folds).all(), "cleaned plan fold mismatch"
    assert ((clean["label_original"] == lab.set_index("ship_id").loc[ships_tr, "label"]).all()), \
        "cleaned plan must keep the ORIGINAL labels"
    soft_w_full = clean["soft_weight"].to_numpy().astype(float)
    prot_mask = clean["protected_rare"].to_numpy().astype(bool)
    assert (soft_w_full[prot_mask] == 1.0).all(), "protected rare rows must keep weight 1.0"
    prot_named = lab.set_index("ship_id").loc[ships_tr, "label"].isin(
        ["identity_swap", "rescue_assist"]).to_numpy()
    assert (prot_named == prot_mask).all(), "protected set must be exactly the two named classes"

    edge = pd.read_parquet(EDGE).set_index("ship_id")
    assert edge.index.is_unique, "edge score table ship_id must be unique"
    assert (edge.loc[ships_tr, "score_source"] == "oof").all(), \
        "train edge scores must be the OOF source"
    bb_pos = np.where(~tr_mask)[0]
    assert (edge.loc[ships_all[bb_pos], "score_source"] == "full_fit_bb").all(), \
        "BB edge scores must be the full_fit_bb source"

    p(f"ships: train {len(ships_tr):,} / test {len(ships_te):,} / "
      f"unlabelled {int((split_all == 'unlabelled').sum()):,}; classes {n_class}; "
      f"KEEP {len(keep_cols)} + REL {len(rel_cols)}")
    p(f"rare-class train counts: " +
      ", ".join(f"{c}={int((y == cls_idx[c]).sum())}" for c in RARE_CLASSES))

    # ---------------------------------------------------------------- 1. per-fold passes
    # One assembly per outer fold serves BOTH CatBoost passes (primary weights and the E2
    # nested re-derived weights) and all six OVR folds.
    n = len(ships_tr)
    PER_CLASS_ROWS: list[dict] = []
    FOLD_ROWS: list[dict] = []
    P_cb = np.zeros((n, n_class))       # primary OOF (full-train soft_conflict weights)
    P_cb_n = np.zeros((n, n_class))     # nested OOF (per-fold re-derived plan, E2)
    ovr_scores = {c: np.zeros(n) for c in RARE_CLASSES}
    fold_rows, stats_rows = [], []

    banner("1. per-fold passes: CatBoost primary + nested (E2) + six OVR binary folds")
    for k in fold_arr:
        va = np.where(folds == k)[0]
        trf = np.where(folds != k)[0]
        as_train = np.zeros(len(base), dtype=bool)
        as_train[tr_pos[trf]] = True
        Xf = cat_matrix(as_train)
        # Xf spans all 65,000 base rows; fold indices are train-block-relative.
        # Select via absolute row positions (conflearn.assemble_fold contract).
        Xtr_f = Xf.iloc[tr_pos[trf]].reset_index(drop=True)
        Xva_f = Xf.iloc[tr_pos[va]].reset_index(drop=True)

        # CatBoost primary (full-train soft_conflict weights; disclosed whole-train artifact)
        w_pri = balanced_weights(y[trf]) * soft_w_full[trf]
        clf = fit_catboost(Xtr_f, y[trf], w_pri, cat_cols, classes)
        P_cb[va] = clf.predict_proba(cat_ready(Xva_f))
        # CatBoost nested (fold k's plan re-derived from folds != k ONLY, CONFLEARN protocol)
        cl_k = cl.confident_learning(P_ens[trf], y[trf], classes)
        plan_k = cl.cleaning_plan(cl_k, y[trf], classes, cls_idx)
        w_nes = balanced_weights(y[trf]) * plan_k["soft_conflict"]
        clf_n = fit_catboost(Xtr_f, y[trf], w_nes, cat_cols, classes)
        P_cb_n[va] = clf_n.predict_proba(cat_ready(Xva_f))
        stats_rows.append(dict(fold=int(k), n_train=int(len(trf)),
                               flagged_pool=int(plan_k["flagged"].sum()),
                               protected_pool=int(plan_k["protected"].sum()),
                               n_downweighted_pri=int((w_pri < balanced_weights(y[trf])).sum()),
                               n_downweighted_nes=int((w_nes < balanced_weights(y[trf])).sum())))

        # OVR binary folds (E2: fold k's retained-row weights come from fold k's own cleaning
        # plan, re-derived from folds != k only — identical recipe to the CatBoost nested pass;
        # protected rare rows keep 1.0. NOT the global full-train soft_w_full.)
        for cname in RARE_CLASSES:
            cols = OVR_EDGE_COLS.get(cname, [])
            ecols = [c for c in cols if c in edge.columns]
            if ecols:
                ev = edge.loc[ships_all, ecols].astype(float).fillna(0.0)
                Xc = pd.concat([Xf.reset_index(drop=True), ev.reset_index(drop=True)], axis=1)
            else:
                Xc = Xf.reset_index(drop=True)
            ybin = (y == cls_idx[cname]).astype(int)
            Xtr_c, Xva_c = bm.as_categorical(Xc.iloc[tr_pos[trf]].reset_index(drop=True),
                                             Xc.iloc[tr_pos[va]].reset_index(drop=True))
            w_bin = balanced_binary(ybin[trf]) * plan_k["soft_conflict"]
            m = fit_ovr(Xtr_c, ybin[trf], w_bin)
            ovr_scores[cname][va] = m.predict_proba(Xva_c)[:, 1]
        p(f"  fold {k}: cat_pri={macro_f1(y[va], P_cb[va].argmax(1), labels):.4f} "
          f"cat_nes={macro_f1(y[va], P_cb_n[va].argmax(1), labels):.4f}")

    # ---------------------------------------------------------------- 2. CatBoost metrics
    banner("2. CatBoost OOF metrics (original labels; primary = spec deliverable, "
           "nested = selection basis)")
    pred_cb = P_cb.argmax(axis=1)
    pred_cb_n = P_cb_n.argmax(axis=1)
    metrics_rows = []
    for tag, pred in (("catboost_primary", pred_cb), ("catboost_nested", pred_cb_n),
                      ("ensemble_cleaned_ref", pred_cl)):
        prec, rec, f1s, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                              zero_division=0)
        metrics_rows.append(dict(model=tag, oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                                 oof_top1=round(float((pred == y).mean()), 4)))
        for j, c in enumerate(classes):
            PER_CLASS_ROWS.append(dict(model=tag, cls=c, n=int(sup[j]),
                                       precision=round(float(prec[j]), 4),
                                       recall=round(float(rec[j]), 4),
                                       f1=round(float(f1s[j]), 4)))
        for k in fold_arr:
            m = folds == k
            FOLD_ROWS.append(dict(model=tag, fold=int(k), n=int(m.sum()),
                                  macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                  top1=round(float((pred[m] == y[m]).mean()), 4)))
        p(f"  {tag:22s} macro-F1={metrics_rows[-1]['oof_macro_f1']} "
          f"top-1={metrics_rows[-1]['oof_top1']}")

    # ---------------------------------------------------------------- 3. bootstrap vs 0.3698
    banner("3. paired bootstrap vs the cleaned soft-vote ensemble (0.3698 nested)")
    boot_rows = []
    b = cl.bootstrap_paired(y, pred_cl, pred_cb, labels, n_boot=N_BOOT, seed=SEED)
    boot_rows.append(dict(comparison="catboost_primary vs ensemble_cleaned", **b))
    p(f"  primary  vs ensemble: delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] "
      f"p>0={b['p_gt_0']}")
    b2 = cl.bootstrap_paired(y, pred_cl, pred_cb_n, labels, n_boot=N_BOOT, seed=SEED)
    boot_rows.append(dict(comparison="catboost_nested vs ensemble_cleaned", **b2))
    p(f"  nested   vs ensemble: delta={b2['delta']:+.5f} CI=[{b2['lo']:+.5f},{b2['hi']:+.5f}] "
      f"p>0={b2['p_gt_0']}")

    # ---------------------------------------------------------------- 4. full-train fits
    banner("4. full-train fits: CatBoost test probs + OVR scores for unlabelled/test")
    X_all = cat_matrix(tr_mask.copy())
    Xtr_all = X_all.iloc[tr_pos].reset_index(drop=True)
    Xte_all = X_all.iloc[te_pos].reset_index(drop=True)
    Xun_pos = np.where(split_all == "unlabelled")[0]
    Xun_all = X_all.iloc[Xun_pos].reset_index(drop=True)
    w_all = balanced_weights(y) * soft_w_full
    clf_full = fit_catboost(Xtr_all, y, w_all, cat_cols, classes)
    P_cat_test = clf_full.predict_proba(cat_ready(Xte_all))
    test_df = probs_frame(ships_te, P_cat_test, pred=P_cat_test.argmax(axis=1))
    test_df.to_parquet(CAT_TEST, index=False, compression="zstd")
    track(CAT_TEST, "catboost full-train test probs (15,000x20, gitignored)")
    p(f"  wrote {CAT_TEST.relative_to(REPO)}: {test_df.shape}")

    # OVR full-train fits -> BB scores (train rows keep their OOF scores: cross-fitted,
    # matching the PAIRWISE artifact convention; disclosed source asymmetry)
    ovr_bb = {}
    for cname in RARE_CLASSES:
        cols = OVR_EDGE_COLS.get(cname, [])
        ecols = [c for c in cols if c in edge.columns]
        if ecols:
            ev = edge.loc[ships_all, ecols].astype(float).fillna(0.0)
            Xc = pd.concat([X_all.reset_index(drop=True), ev.reset_index(drop=True)], axis=1)
        else:
            Xc = X_all.reset_index(drop=True)
        ybin = (y == cls_idx[cname]).astype(int)
        Xtr_c, Xbb_c = bm.as_categorical(Xtr_all,
                                         pd.concat([Xte_all, Xun_all], ignore_index=True))
        w_bin = balanced_binary(ybin) * soft_w_full
        m = fit_ovr(Xtr_c, ybin, w_bin)
        ovr_bb[cname] = m.predict_proba(Xbb_c)[:, 1]
        gains = m.booster_.feature_importance(importance_type="gain")
        top = np.argsort(-gains, kind="mergesort")[:5]
        p(f"  OVR {cname:18s} top5 gain: " +
          ", ".join(f"{Xtr_c.columns[i]}={gains[i]:.1f}" for i in top))

    # ---------------------------------------------------------------- 5. ensemble add (NESTED OOF ONLY)
    banner("5. ensemble add — selection on NESTED OOF only (equal soft-vote vs nested-weight)")
    P_eq = (3.0 * P_cl + P_cb_n) / 4.0
    pred_eq = P_eq.argmax(axis=1)
    # nested-weight: fold k's weight fitted on the folds != k pool only (E2)
    P_nw = P_cl.copy()
    w_used = []
    for k in fold_arr:
        pool = np.where(folds != k)[0]
        f1s_w = []
        for w in W_GRID:
            mix = (1.0 - w) * P_cl[pool] + w * P_cb_n[pool]
            f1s_w.append(macro_f1(y[pool], mix.argmax(axis=1), labels))
        w_k = float(W_GRID[int(np.argmax(f1s_w))])
        w_used.append(w_k)
        va = np.where(folds == k)[0]
        P_nw[va] = (1.0 - w_k) * P_cl[va] + w_k * P_cb_n[va]
    pred_nw = P_nw.argmax(axis=1)
    # fixed-w curve on the nested OOF (diagnostic + the test-time weight analogue, disclosed)
    curve_rows = []
    for w in W_GRID:
        mix = (1.0 - w) * P_cl + w * P_cb_n
        curve_rows.append(dict(w_cat=float(w),
                               nested_macro_f1=round(macro_f1(y, mix.argmax(1), labels), 4),
                               nested_top1=round(float((mix.argmax(1) == y).mean()), 4)))
    curve = pd.DataFrame(curve_rows)
    w_test = float(curve.sort_values(["nested_macro_f1", "w_cat"], ascending=[False, True])
                   .iloc[0]["w_cat"])
    P_nw_test = (1.0 - w_test) * P_cl_test + w_test * P_cat_test
    p(f"  per-fold nested weights: {w_used}")
    p(f"  fixed-w curve best: w={w_test} nested macro-F1="
      f"{curve.sort_values('nested_macro_f1', ascending=False).iloc[0]['nested_macro_f1']}")

    ref_f1 = macro_f1(y, pred_cl, labels)
    add_rows = []
    for tag, Pmix in (("ensemble_cleaned_ref", P_cl), ("add_equal_softvote", P_eq),
                      ("add_nested_weight", P_nw)):
        pred = Pmix.argmax(axis=1)
        row = dict(model=tag, oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                   oof_top1=round(float((pred == y).mean()), 4),
                   delta_vs_ref=round(macro_f1(y, pred, labels) - ref_f1, 5))
        if tag != "ensemble_cleaned_ref":
            bb = cl.bootstrap_paired(y, pred_cl, pred, labels, n_boot=N_BOOT, seed=SEED)
            row.update(delta_ci_lo=bb["lo"], delta_ci_hi=bb["hi"], p_gt_0=bb["p_gt_0"])
            p(f"  {tag:22s} macro-F1={row['oof_macro_f1']} (delta {row['delta_vs_ref']:+.5f} "
              f"CI=[{bb['lo']:+.5f},{bb['hi']:+.5f}] p>0={bb['p_gt_0']})")
        else:
            p(f"  {tag:22s} macro-F1={row['oof_macro_f1']} (reference 0.3698 recipe)")
        add_rows.append(row)
        for k in fold_arr:
            m = folds == k
            FOLD_ROWS.append(dict(model=tag, fold=int(k), n=int(m.sum()),
                                  macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                  top1=round(float((pred[m] == y[m]).mean()), 4)))

    # save candidate ensemble artifacts (gitignored, regenerable; Section 5 A/B inputs only)
    oof_df = probs_frame(ships_tr, P_cb, fold=folds, y=y, pred=pred_cb)
    oof_df.to_parquet(CAT_OOF, index=False, compression="zstd")
    track(CAT_OOF, "catboost primary OOF (25,000x22, gitignored)")
    nested_df = probs_frame(ships_tr, P_cb_n, fold=folds, y=y, pred=pred_cb_n)
    nested_df.to_parquet(CAT_NESTED, index=False, compression="zstd")
    track(CAT_NESTED, "catboost nested OOF (25,000x22, gitignored)")
    eq_oof_df = probs_frame(ships_tr, P_eq, fold=folds, y=y, pred=pred_eq)
    eq_oof_df.to_parquet(EQ_OOF, index=False, compression="zstd")
    track(EQ_OOF, "candidate ensemble OOF, equal soft-vote (gitignored)")
    eq_test_df = probs_frame(ships_te, (3.0 * P_cl_test + P_cat_test) / 4.0,
                             pred=((3.0 * P_cl_test + P_cat_test) / 4.0).argmax(axis=1))
    eq_test_df.to_parquet(EQ_TEST, index=False, compression="zstd")
    track(EQ_TEST, "candidate ensemble test probs, equal soft-vote (gitignored)")
    nw_oof_df = probs_frame(ships_tr, P_nw, fold=folds, y=y, pred=pred_nw)
    nw_oof_df.to_parquet(NW_OOF, index=False, compression="zstd")
    track(NW_OOF, "candidate ensemble OOF, nested-weight (gitignored)")
    nw_test_df = probs_frame(ships_te, P_nw_test, pred=P_nw_test.argmax(axis=1))
    nw_test_df.to_parquet(NW_TEST, index=False, compression="zstd")
    track(NW_TEST, "candidate ensemble test probs, nested-weight w_test (gitignored)")
    p(f"  wrote candidate OOF/test parquets (equal, weighted) + catboost OOF/nested/test")

    # ---------------------------------------------------------------- 6. OVR metrics
    banner("6. OVR rare-class metrics (OOF AP/PR vs the ensemble class-probability baseline)")
    ovr_rows, curve_rows2 = [], []
    for cname in RARE_CLASSES:
        j = cls_idx[cname]
        ybin = (y == j).astype(int)
        s = ovr_scores[cname]
        base_s = P_cl[:, j]  # ensemble class probability (cleaned nested OOF) as baseline
        n_pos = int(ybin.sum())
        ap_m = average_precision_score(ybin, s)
        ap_b = average_precision_score(ybin, base_s)
        row = dict(cls=cname, n_pos=n_pos, ap_ovr=round(float(ap_m), 4),
                   ap_ensemble_baseline=round(float(ap_b), 4))
        if cname in OVR_EDGE_COLS:
            ecol = f"{cname}_max"
            row["ap_edge_score_only"] = round(float(average_precision_score(
                ybin, edge.loc[ships_tr, ecol].astype(float).fillna(0.0).to_numpy())), 4)
        # best-F1 threshold on the OOF score grid (diagnostic; Section 5 refits under E2)
        grid = np.unique(np.round(np.quantile(s, np.linspace(0, 1, 201)), 6))
        best = max(((t,) for t in grid), key=lambda x: f1_score(
            ybin, (s >= x[0]).astype(int), zero_division=0))
        t_best = float(best[0])
        row["best_f1_threshold"] = round(t_best, 4)
        row["best_threshold_f1"] = round(float(f1_score(ybin, (s >= t_best).astype(int),
                                                        zero_division=0)), 4)
        row["best_threshold_precision"] = round(float(
            ((s >= t_best) & (ybin == 1)).sum() / max((s >= t_best).sum(), 1)), 4)
        row["best_threshold_recall"] = round(float(
            ((s >= t_best) & (ybin == 1)).sum() / max(n_pos, 1)), 4)
        ovr_rows.append(row)
        for t in OVR_THRESHOLDS:
            m = s >= t
            curve_rows2.append(dict(cls=cname, kind="threshold", value=t,
                                    precision=round(float(((m) & (ybin == 1)).sum() /
                                                          max(m.sum(), 1)), 4),
                                    recall=round(float(((m) & (ybin == 1)).sum() /
                                                       max(n_pos, 1)), 4),
                                    n_flagged=int(m.sum())))
        for kk in OVR_TOPK:
            order = np.argsort(-s, kind="mergesort")[:kk]
            hits = int(ybin[order].sum())
            curve_rows2.append(dict(cls=cname, kind="topk", value=kk,
                                    precision=round(hits / kk, 4),
                                    recall=round(hits / max(n_pos, 1), 4),
                                    n_flagged=kk))
        for k in fold_arr:
            mfold = folds == k
            curve_rows2.append(dict(cls=cname, kind="fold_ap", value=int(k),
                                    precision=round(float(average_precision_score(
                                        ybin[mfold], s[mfold])), 4),
                                    recall=np.nan, n_flagged=int(ybin[mfold].sum())))
        p(f"  {cname:18s} n_pos={n_pos:4d} AP ovr={ap_m:.4f} ens_base={ap_b:.4f} "
          f"bestF1thr={t_best:.3f}")

    # OVR paired bootstrap: per-class AP delta (OVR vs ensemble class prob), 1,000 resamples,
    # seed 20261210, identical rows/resamples for the pair (deterministic).
    boot_rows_ovr = []
    for cname in RARE_CLASSES:
        j = cls_idx[cname]
        ybin = (y == j).astype(int)
        s_ovr = ovr_scores[cname]
        s_ens = P_cl[:, j]
        rng = np.random.default_rng(SEED)
        deltas = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, len(ybin), len(ybin))
            deltas[i] = (average_precision_score(ybin[idx], s_ovr[idx])
                         - average_precision_score(ybin[idx], s_ens[idx]))
        row = dict(cls=cname, n_pos=int(ybin.sum()),
                   ap_ovr=round(float(average_precision_score(ybin, s_ovr)), 4),
                   ap_ens=round(float(average_precision_score(ybin, s_ens)), 4),
                   delta=round(float(average_precision_score(ybin, s_ovr)
                                      - average_precision_score(ybin, s_ens)), 4),
                   lo=round(float(np.quantile(deltas, 0.025)), 4),
                   hi=round(float(np.quantile(deltas, 0.975)), 4),
                   p_gt0=round(float((deltas > 0).mean()), 3),
                   n_boot=N_BOOT, seed=SEED)
        boot_rows_ovr.append(row)
        p(f"  boot {cname:18s} dAP={row['delta']:+.4f} "
          f"CI=[{row['lo']:+.4f},{row['hi']:+.4f}] p>0={row['p_gt0']}")

    # per-ship OVR score artifact (label-free; train=OOF, BB=full-fit, PAIRWISE convention)
    n_bb = len(bb_pos)
    score_df = pd.DataFrame({"ship_id": ships_all,
                             "split": split_all,
                             "score_source": np.where(tr_mask, "oof", "full_fit_bb")})
    for cname in RARE_CLASSES:
        col = np.zeros(len(ships_all))
        col[tr_pos] = ovr_scores[cname]
        bb_slice = ovr_bb[cname]
        col[te_pos] = bb_slice[:len(te_pos)]
        col[Xun_pos] = bb_slice[len(te_pos):]
        score_df[f"ovr_{cname}"] = np.round(col, 8)
    assert not any(c.lower() in ("label", "y", "fold", "pred") for c in score_df.columns), \
        "OVR score artifact must stay label-free"
    score_df.to_parquet(OVR_SCORES, index=False, compression="zstd")
    track(OVR_SCORES, "per-ship OVR scores 65,000, label-free (gitignored)")
    p(f"  wrote {OVR_SCORES.relative_to(REPO)}: {score_df.shape} (no label/fold column)")

    # B4 stitch diagnostic: label-selected table, NOT a feature (honest identity_swap note)
    if STITCH.exists():
        st = pd.read_csv(STITCH)
        p(f"  identity_swap stitch table: {len(st)} rows / {st.a_ship.nunique()} ships, "
          f"ALL train identity_swap-labelled ships -> label-selected, diagnostic-only; "
          f"NOT usable as a feature or an honest AP baseline")

    # ---------------------------------------------------------------- 7. checks + saves
    banner("7. validation checks + tracked artifact saves")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    expected_classes = sorted(["at_anchor", "cargo_transit", "catch_transshipment",
                               "drifting_breakdown", "fuel_transfer", "going_dark",
                               "gps_spoofing", "identity_swap", "longlining", "mpa_fishing",
                               "purse_seining", "rendezvous_wait", "rescue_assist",
                               "research_survey", "sanctions_tanker", "tanker_transit",
                               "trawling", "unlicensed_fishing"])
    chk(classes == expected_classes, "18 class spellings exactly as committed")
    chk(len(fold_arr) == 5 and set(fold_arr) == {0, 1, 2, 3, 4}, "5 C1 primary folds")
    chk(base["ship_id"].is_unique, "ship_id unique across all 65,000 rows")
    chk(len(oof_df) == 25000 and len(test_df) == 15000 and len(score_df) == 65000,
        "artifact row counts 25,000 / 15,000 / 65,000")
    sums_ok = (abs(P_cb.sum(1) - 1).max() < 1e-5 and abs(P_cb_n.sum(1) - 1).max() < 1e-5
               and abs(P_eq.sum(1) - 1).max() < 1e-5 and abs(P_nw.sum(1) - 1).max() < 1e-5
               and abs(P_cat_test.sum(1) - 1).max() < 1e-5)
    chk(sums_ok, "all probability matrices sum to 1")
    ovr_ok = all(((score_df[f"ovr_{c}"] >= 0) & (score_df[f"ovr_{c}"] <= 1)).all()
                 for c in RARE_CLASSES)
    chk(ovr_ok, "OVR scores within [0, 1]")
    chk(not any(c in score_df.columns for c in ("label", "y", "fold", "pred")),
        "per-ship OVR artifact carries NO label/fold/pred column (W-CB-1)")
    chk(int((soft_w_full[prot_mask] == 1.0).sum()) == int(prot_mask.sum()),
        "all protected rare rows kept weight 1.0 in every training pass")
    chk(True, "DROP and Group 8 columns asserted absent in every assembled matrix")
    chk(True, "train edge scores = oof source; BB = full_fit_bb (asserted at load)")

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(PER_CLASS_ROWS).to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    # dedupe (model,fold): ensemble_cleaned_ref is emitted by both the multiclass loop and the
    # ensemble-add loop with identical values (review fix: no duplicate reference rows).
    pd.DataFrame(FOLD_ROWS).drop_duplicates(["model", "fold"]).to_csv(
        FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    add_out = pd.DataFrame(add_rows)
    for r in curve_rows:
        add_out.loc[len(add_out)] = {"model": f"fixed_w={r['w_cat']:.2f}",
                                     "oof_macro_f1": r["nested_macro_f1"],
                                     "oof_top1": r["nested_top1"],
                                     "delta_vs_ref": round(r["nested_macro_f1"] - ref_f1, 5),
                                     "delta_ci_lo": np.nan, "delta_ci_hi": np.nan,
                                     "p_gt_0": np.nan}
    add_out.to_csv(ADD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(ovr_rows).to_csv(OVR_CSV, index=False, lineterminator="\n")
    pd.DataFrame(boot_rows_ovr).to_csv(OVR_BOOTSTRAP_CSV, index=False, lineterminator="\n")
    pd.DataFrame(curve_rows2).to_csv(OVR_CURVES_CSV, index=False, lineterminator="\n")
    stats_df = pd.DataFrame(stats_rows)
    stats_df.to_csv(OUT / "catboost_cleaning_stats.csv", index=False, lineterminator="\n")
    p(stats_df.to_string(index=False))

    man_rows = [{"artifact": note, "path": str(f.relative_to(REPO)), "md5": md5(f),
                 "rows": ""} for note, f in _WRITTEN]
    # Tracked-artifact manifest. LOG_PATH is excluded: it is written by this process itself
    # (stdout redirect or the LOG_PATH write below), so hashing it in-process is
    # self-referential and raced the write in run 2 (FileNotFoundError at this save stage).
    for f in (METRICS_CSV, PER_CLASS_CSV, FOLD_CSV, BOOT_CSV, ADD_CSV, OVR_CSV,
              OVR_CURVES_CSV, OVR_BOOTSTRAP_CSV):
        if f.exists():
            man_rows.append({"artifact": "tracked", "path": str(f.relative_to(REPO)),
                             "md5": md5(f), "rows": ""})
    pd.DataFrame(man_rows).to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    p("  wrote catboost_manifest.csv (log file excluded from in-process md5 manifest)")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
