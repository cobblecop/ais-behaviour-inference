#!/usr/bin/env python
"""C3 — noisy-label EVALUATION harness (label-aware on TRAIN ships only, W-C3-1).

What this script does
---------------------
1. Builds the C2 candidate matrix (label-free; `c2_adversarial_validation.build_matrix`) and keeps
   only the transfer-safe features from the committed C2 manifest: **KEEP** as-is and
   **RELATIVISE** as a per-fold, per-sea quantile (never the raw value); **DROP** never.
2. Trains a small diverse ensemble (2 x LightGBM + 1 x XGBoost, SEED=20261210, balanced class
   weights) on the **C1 primary folds** (`work/reports/c1_folds_primary.csv`) — no random splits,
   no in-sample predictions: every OOF prediction comes from a model that never saw that ship's
   fold.
3. Reports OOF metrics: standard macro-F1 (+ per-class table), a PRE-REGISTERED clean-subset
   macro-F1 (agreement >= 2/3 and prob(given label) >= 0.7, with 0.5/0.8 sensitivity), a
   confident-learning-style class-joint noise estimate, and a DIAGNOSTIC-ONLY likely-mislabel list.
4. Demonstrates the harness on two pre-registered settings and picks between them on **standard
   OOF macro-F1 only**.

LABEL DISCIPLINE (W-C3-1): `train_labels.csv` is read ONLY as (i) the supervised target and
(ii) the evaluation reference, for TRAIN ships. It is never a feature, never a prior, never a
threshold fitted on the clean subset. The clean subset is diagnostic/optimistic and is NEVER used
for model selection, tuning or training. No unlabelled/test labels exist or are inferred; no
sample_submission labels, no leaderboard, no external data, no submission.

Run (repo root, pinned env):
  uv run work/scripts/c3_noisy_eval.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
SEED = 20261210

MANIFEST = OUT / "c2_feature_manifest.csv"
FOLDS = OUT / "c1_folds_primary.csv"
METRICS_CSV = OUT / "c3_metrics.csv"
PER_CLASS_CSV = OUT / "c3_per_class.csv"
NOISE_CSV = OUT / "c3_noise_estimate.csv"
MISLABEL_CSV = OUT / "c3_likely_mislabels.csv"
OOF_PARQUET = OUT / "c3_oof_probs.parquet"
LOG_PATH = OUT / "c3_output.txt"

CLEAN_MAIN = 0.70          # pre-registered
CLEAN_SENS = (0.50, 0.80)  # pre-registered sensitivity band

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


def load_c2_module():
    path = REPO / "work" / "scripts" / "c2_adversarial_validation.py"
    spec = importlib.util.spec_from_file_location("c2_adv", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- feature preparation
def per_sea_quantile_map(ref_values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """101 breakpoints of the reference distribution -> uniform grid in [0, 1]."""
    v = ref_values[np.isfinite(ref_values)]
    if len(v) == 0 or np.nanmax(v) == np.nanmin(v):
        return np.array([0.0, 1.0]), np.array([0.5, 0.5])
    q = np.quantile(v, np.linspace(0.0, 1.0, 101))
    # strictly increasing for np.interp
    q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12
    return q, np.linspace(0.0, 1.0, 101)


def build_features(m: pd.DataFrame, feats: list[str], rel: list[str], as_mask: np.ndarray,
                   fold_train_as: np.ndarray, bb_mask: np.ndarray) -> pd.DataFrame:
    """KEEP as-is; RELATIVISE via the per-sea quantile fitted on the FOLD'S training data."""
    X = pd.DataFrame(index=np.arange(len(m)))
    for f in feats:
        col = m[f].astype(float)
        if f in rel:
            q_as, gr = per_sea_quantile_map(m.loc[fold_train_as, f].to_numpy(dtype=float))
            q_bb, _ = per_sea_quantile_map(m.loc[bb_mask, f].to_numpy(dtype=float))
            vals = np.where(as_mask, np.interp(col.fillna(-1).to_numpy(), q_as, gr),
                            np.interp(col.fillna(-1).to_numpy(), q_bb, gr))
            X[f] = vals
        else:
            X[f] = col.fillna(-1.0).to_numpy()
    return X


def fit_lgb(Xtr, ytr, wtr, cats, num_class, leaves, lr, ff, subsample, min_child, max_bin):
    """One LightGBM member. SEED is fixed for EVERY member — diversity comes from the explicit
    hyper-parameters, never from a perturbed seed (single-project-seed policy)."""
    import lightgbm as lgb

    params = dict(objective="multiclass", num_class=num_class, n_estimators=150, learning_rate=lr,
                  num_leaves=leaves, min_child_samples=min_child, colsample_bytree=ff,
                  subsample=subsample, subsample_freq=1, max_bin=max_bin, deterministic=True,
                  force_row_wise=True, num_threads=4, random_state=SEED, verbose=-1)
    clf = lgb.LGBMClassifier(**params)
    clf.fit(Xtr, ytr, sample_weight=wtr, categorical_feature=cats)
    return clf


def fit_xgb(Xtr, ytr, wtr, num_class):
    """One XGBoost member. Uses ALL features, including the two categorical codes, via native
    categorical support (enable_categorical=True) — nothing is dropped."""
    import xgboost as xgb

    clf = xgb.XGBClassifier(n_estimators=150, learning_rate=0.1, max_depth=4,
                            subsample=0.9, colsample_bytree=0.8, tree_method="hist",
                            enable_categorical=True, max_cat_to_onehot=32,
                            objective="multi:softprob", num_class=num_class, n_jobs=4,
                            random_state=SEED, verbosity=0)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


def balanced_weights(y: np.ndarray) -> np.ndarray:
    vc = np.bincount(y, minlength=y.max() + 1).astype(float)
    w = np.where(vc > 0, len(y) / (len(vc) * np.maximum(vc, 1.0)), 0.0)
    return w[y]


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def ensemble(probs: np.ndarray) -> np.ndarray:
    return probs.mean(axis=0)


def clean_subset_eval(y, pred, proba, agree, labels, thr):
    given_p = proba[np.arange(len(y)), y]
    mask = (agree >= 2) & (given_p >= thr)
    if mask.sum() == 0:
        return dict(n=0, frac=0.0, macro_f1=float("nan"))
    return dict(n=int(mask.sum()), frac=float(mask.mean()),
                macro_f1=macro_f1(y[mask], pred[mask], labels))


def confident_learning_noise(y: np.ndarray, pred: np.ndarray, n_class: int,
                             labels: list[str]) -> pd.DataFrame:
    """Class-conditional joint of given vs predicted -> estimated per-class error rate.

    Confident-learning flavour without any threshold: for every given class, the off-diagonal
    mass of P(predicted | given) is the (upper-bound) estimate of its label noise, and the
    largest off-diagonal cell names the dominant confusion.
    """
    rows = []
    for i, name in enumerate(labels):
        m = y == i
        if not m.any():
            continue
        off = int((pred[m] != i).sum())
        top = np.bincount(pred[m], minlength=n_class)
        top[i] = 0
        j = int(np.argmax(top))
        rows.append(dict(given=name, n_given=int(m.sum()), n_offdiag=off,
                         est_error_rate=round(off / int(m.sum()), 4),
                         top_confusion=labels[j] if top[j] > 0 else "",
                         top_confusion_n=int(top[j]) if top[j] > 0 else 0))
    return pd.DataFrame(rows)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    banner("C3 — noisy-label evaluation harness (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv is the supervised TARGET + evaluation reference, TRAIN ships only")
    p("        (E10 W-C3-1). Never a feature, prior or threshold; clean subset never used to select.")

    # ---------------- features from the C2 manifest ------------------------------------
    banner("1. feature set (C2 manifest gate: KEEP + per-fold/per-sea RELATIVISE only)")
    man = pd.read_csv(MANIFEST)
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    feats = keep + rel
    cats = [f for f in feats if f in ("vessel_type_code", "flag_code")]
    p(f"  KEEP={len(keep)} RELATIVISE={len(rel)} -> {len(feats)} features "
      f"(categorical: {', '.join(cats)})")
    p(f"  DROP never used: {', '.join(man.loc[man.decision == 'DROP', 'feature'])}")

    c2 = load_c2_module()
    p("  building the C2 candidate matrix (label-free) ...")
    m = c2.build_matrix()
    as_mask = (m["domain"] == 0).to_numpy()
    bb_mask = ~as_mask

    folds_df = pd.read_csv(FOLDS)
    lab = pd.read_csv(REPO / "train_labels.csv")
    as_ships = m.loc[as_mask, "ship_id"].reset_index(drop=True)
    y_s = as_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y_s.isna().any():
        raise RuntimeError("train labels missing for some AS ships")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = y_s.map(cls_idx).to_numpy()
    p(f"  train ships={len(as_ships)} classes={len(classes)}")

    fold_s = as_ships.to_frame("ship_id").merge(folds_df[["ship_id", "fold"]], on="ship_id",
                                                how="left")["fold"]
    folds = fold_s.to_numpy()
    p("  fold sizes: " + ", ".join(f"{k}={int((folds == k).sum())}" for k in sorted(np.unique(folds))))
    p(f"  label counts: {dict(sorted(pd.Series(y_s).value_counts().items(), key=lambda kv: -kv[1]))}")

    # ---------------- two pre-registered settings --------------------------------------
    banner("2. OOF ensemble on the C1 primary folds (no random splits, no in-sample preds)")
    # per-fold relativisation: the RELATIVISE columns are rebuilt inside each fold's view
    settings = []
    for name, weighted in (("S1_balanced", True), ("S2_uniform", False)):
        p(f"  [{name}] fitting 3 models x 5 folds (balanced weights={weighted}) ...")
        probs = np.zeros((3, len(y), len(classes)))
        for k in sorted(np.unique(folds)):
            va_idx = np.where(folds == k)[0]
            tr_idx = np.where(folds != k)[0]
            as_global = np.where(as_mask)[0]
            as_train = np.zeros(len(m), dtype=bool)
            as_train[as_global[tr_idx]] = True
            Xf = build_features(m, feats, rel, as_mask, as_train, bb_mask)
            Xtr = Xf.iloc[as_global[tr_idx]]
            Xva = Xf.iloc[as_global[va_idx]]
            ytr = y[tr_idx]
            wtr = balanced_weights(ytr) if weighted else np.ones(len(ytr))
            Xtr_c = Xtr.copy()
            Xva_c = Xva.copy()
            for c in cats:
                Xtr_c[c] = Xtr_c[c].astype(int).astype("category")
                Xva_c[c] = Xva_c[c].astype(int).astype("category")
            m1 = fit_lgb(Xtr_c, ytr, wtr, cats, len(classes), leaves=15, lr=0.10, ff=0.8,
                         subsample=0.9, min_child=20, max_bin=255)
            probs[0, va_idx] = m1.predict_proba(Xva_c)
            m2 = fit_lgb(Xtr_c, ytr, wtr, cats, len(classes), leaves=31, lr=0.07, ff=0.6,
                         subsample=0.7, min_child=40, max_bin=63)
            probs[1, va_idx] = m2.predict_proba(Xva_c)
            m3 = fit_xgb(Xtr_c, ytr, wtr, len(classes))
            probs[2, va_idx] = m3.predict_proba(Xva_c)
        P = ensemble(probs)
        pred = P.argmax(axis=1)
        agree = np.sum([probs[j].argmax(axis=1) == y for j in range(3)], axis=0)
        settings.append(dict(name=name, probs=probs, P=P, pred=pred, agree=agree))
        p(f"      standard OOF macro-F1 = {macro_f1(y, pred, sorted(cls_idx.values())):.4f}")

    # ---------------- evaluation report -------------------------------------------------
    banner("3. metrics (standard OOF vs pre-registered clean subset)")
    labels = list(range(len(classes)))
    best = max(settings, key=lambda s: macro_f1(y, s["pred"], labels))
    p(f"  selected on STANDARD OOF macro-F1 only: {best['name']}")

    rows = []
    for s in settings:
        std = macro_f1(y, s["pred"], labels)
        row = dict(setting=s["name"], oof_macro_f1=round(std, 4), n=len(y))
        for thr in (CLEAN_SENS[0], CLEAN_MAIN, CLEAN_SENS[1]):
            cs = clean_subset_eval(y, s["pred"], s["P"], s["agree"], labels, thr)
            row[f"clean_f1_p{int(thr * 100)}"] = round(cs["macro_f1"], 4)
            row[f"clean_n_p{int(thr * 100)}"] = cs["n"]
            row[f"clean_frac_p{int(thr * 100)}"] = round(cs["frac"], 4)
        rows.append(row)
    met = pd.DataFrame(rows)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    p(met.to_string(index=False))

    prec, rec, f1, sup = precision_recall_fscore_support(y, best["pred"], labels=labels,
                                                         zero_division=0)
    per_class = pd.DataFrame({"label": classes, "support": sup,
                              "precision": np.round(prec, 4), "recall": np.round(rec, 4),
                              "f1": np.round(f1, 4)})
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    p("")
    p(per_class.to_string(index=False))

    banner("4. confident-learning-style noise estimate (OOF, selected setting)")
    noise = confident_learning_noise(y, best["pred"], len(classes), classes)
    noise.to_csv(NOISE_CSV, index=False, lineterminator="\n")
    p(noise.to_string(index=False))
    p("")
    p(f"  pooled off-diagonal share (naive, model-error dominated) = "
      f"{noise.n_offdiag.sum() / noise.n_given.sum():.4f} "
      f"({int(noise.n_offdiag.sum())}/{int(noise.n_given.sum())} ships)")
    p("  NOTE: this off-diagonal share is an UPPER bound on label noise — it is dominated by "
      "model error at this macro-F1, so it must not be read as a mislabel rate.")

    # a better-behaved proxy: unanimous + very confident, where model error is smallest
    unan = np.all([best["probs"][j].argmax(axis=1) == pred for j in range(3)], axis=0)
    conf_all = best["P"][np.arange(len(y)), pred]
    hc = unan & (conf_all >= 0.90)
    hc_conflict = float((pred[hc] != y[hc]).mean()) if hc.any() else float("nan")
    p(f"  unanimous + p>=0.90 band: n={int(hc.sum())} "
      f"({hc.mean():.3f} of ships), conflict share = {hc_conflict:.4f} "
      "(lower-bound-ish noise proxy, still model-error contaminated)")

    banner("5. DIAGNOSTIC-ONLY likely-mislabel list")
    conf = best["P"][np.arange(len(y)), best["P"].argmax(axis=1)]
    given = y
    predl = best["pred"]
    mask = given != predl
    mis = pd.DataFrame({
        "ship_id": as_ships.to_numpy()[mask],
        "given_label": [classes[g] for g in given[mask]],
        "predicted_label": [classes[pr] for pr in predl[mask]],
        "confidence": np.round(conf[mask], 4),
        "models_giving_given_label": best["agree"][mask],
        "models_agreeing_with_prediction": np.sum(
            [best["probs"][j].argmax(axis=1)[mask] == predl[mask] for j in range(3)], axis=0),
        "note": "DIAGNOSTIC ONLY - never a feature, prior, threshold or training signal",
    }).sort_values(["confidence", "ship_id"], ascending=[False, True], kind="mergesort")
    mis.to_csv(MISLABEL_CSV, index=False, lineterminator="\n")
    p(f"  {len(mis)} ships with given != predicted OOF; wrote {MISLABEL_CSV.relative_to(REPO)}")
    p(f"  high-confidence conflicts (>=0.7): {int((mis.confidence >= 0.7).sum())}; "
      f"unanimous-model conflicts: {int((mis.models_agreeing_with_prediction == 3).sum())}")
    p("  [!] This file is DIAGNOSTIC. It is NOT a relabelled training set and must never be "
      "imported as a feature, prior or threshold (E2/E9/W-C3-1).")

    oof = pd.DataFrame(best["P"], columns=[f"p_{c}" for c in classes])
    oof.insert(0, "ship_id", as_ships.to_numpy())
    oof.insert(1, "given_label", [classes[g] for g in y])
    oof.insert(2, "predicted_label", [classes[p_] for p_ in best["pred"]])
    oof.to_parquet(OOF_PARQUET, index=False, compression="zstd")
    p(f"  wrote {OOF_PARQUET.relative_to(REPO)} (gitignored; label-derived diagnostic cache)")

    banner("6. summary")
    p(f"  standard OOF macro-F1          : {macro_f1(y, best['pred'], labels):.4f}  "
      f"({best['name']})")
    p(f"  clean-subset macro-F1 (p>=0.7) : "
      f"{clean_subset_eval(y, best['pred'], best['P'], best['agree'], labels, CLEAN_MAIN)['macro_f1']:.4f}"
      f"  (diagnostic/optimistic, NOT used for selection)")
    p(f"  naive OOF error estimate       : {noise.n_offdiag.sum() / noise.n_given.sum():.4f} "
      "(upper bound, model-error dominated)")
    p(f"  unanimous+p>=0.90 conflict rate: {hc_conflict:.4f} (n={int(hc.sum())})")
    LOG_PATH.write_text("\n".join(_LOG) + "\n", encoding="utf-8", newline="\n")
    print(f"\nlog written: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
