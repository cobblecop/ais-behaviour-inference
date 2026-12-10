#!/usr/bin/env python
"""BASE — first validated tabular baseline + submission (Section 4).

Inputs (all label-free feature artefacts produced by FE1):
  work/features/fe1_base.parquet           KEEP features only (production matrix)
  work/features/fe1_raw_components.parquet raw components for the RELATIVISE features
  work/reports/c2_feature_manifest.csv     the gate: KEEP as-is, RELATIVISE via fold_relativise(),
                                           DROP never
  work/reports/c1_folds_primary.csv        the C1 primary folds (5-fold SGKF, no random split)

Model: LightGBM multiclass (primary baseline) + a second LightGBM and an XGBoost for diversity,
all at SEED=20261210, class-balanced sample weights (E8), argmax prediction, NO threshold tuning
and NO per-class multipliers (that is Section 5).

LABEL DISCIPLINE: `train_labels.csv` is read ONLY as the supervised target and evaluation
reference for TRAIN ships. It is never a feature, never a prior, never a threshold. No
sample_submission label value, no leaderboard, no external data, no token.

Run (repo root, pinned env):
  uv run work/scripts/baseline_model.py
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support)

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

BASE_PARQUET = FEAT / "fe1_base.parquet"
RAW_PARQUET = FEAT / "fe1_raw_components.parquet"
# The FE1 manifest is the per-column gate for the FE1 artefacts (it already applies the C2
# decisions verbatim, plus the label-free KS/rank rule for the columns C2 never saw).
MANIFEST = FEAT / "fe1_feature_manifest.csv"
FOLDS = OUT / "c1_folds_primary.csv"

OOF_PARQUET = OUT / "baseline_oof_probs.parquet"
TEST_PARQUET = OUT / "baseline_test_probs.parquet"
METRICS_CSV = OUT / "baseline_metrics.csv"
PER_CLASS_CSV = OUT / "baseline_per_class.csv"
CONFUSION_CSV = OUT / "baseline_confusion.csv"
CALIB_CSV = OUT / "baseline_calibration.csv"
SUBMISSION = REPO / "outputs" / "submission.csv"
LOG_PATH = OUT / "baseline_output.txt"

CLEAN_MAIN = 0.70
CLEAN_SENS = (0.50, 0.80)
CATS = ("vessel_type_code", "flag_code")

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


def load_fe1_module():
    path = REPO / "work" / "scripts" / "fe1_featurize.py"
    spec = importlib.util.spec_from_file_location("fe1", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """E8: class-balanced weights, computed from the training fold only."""
    vc = np.bincount(y, minlength=y.max() + 1).astype(float)
    return np.where(vc > 0, len(y) / (len(vc) * np.maximum(vc, 1.0)), 0.0)[y]


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def fit_lgb(Xtr, ytr, wtr, n_class, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
            min_child=20, max_bin=255, n_est=200):
    import lightgbm as lgb

    clf = lgb.LGBMClassifier(
        objective="multiclass", num_class=n_class, n_estimators=n_est, learning_rate=lr,
        num_leaves=leaves, min_child_samples=min_child, colsample_bytree=ff,
        subsample=subsample, subsample_freq=1, max_bin=max_bin,
        deterministic=True, force_row_wise=True, num_threads=4,
        random_state=SEED, verbose=-1)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


def fit_xgb(Xtr, ytr, wtr, n_class):
    import xgboost as xgb

    clf = xgb.XGBClassifier(
        n_estimators=200, learning_rate=0.1, max_depth=4, subsample=0.9,
        colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
        num_class=n_class, n_jobs=4, random_state=SEED, verbosity=0)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


def as_categorical(Xtr: pd.DataFrame, Xva: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Both categorical codes as pandas `category` with ONE shared dictionary."""
    Xtr, Xva = Xtr.copy(), Xva.copy()
    for c in CATS:
        if c not in Xtr.columns:
            continue
        # integer codes (XGBoost rejects float category indices), one shared dictionary
        Xtr[c] = Xtr[c].astype(int)
        Xva[c] = Xva[c].astype(int)
        dt = pd.CategoricalDtype(categories=sorted(pd.unique(pd.concat([Xtr[c], Xva[c]]))))
        Xtr[c] = Xtr[c].astype(dt)
        Xva[c] = Xva[c].astype(dt)
    return Xtr, Xva


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    (REPO / "outputs").mkdir(parents=True, exist_ok=True)
    banner("BASE — validated tabular baseline (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only")
    p("        (no label-derived feature, no prior, no threshold, no leaderboard, no token)")

    # ---------------------------------------------------------------- 1. features
    banner("1. feature matrix (C2 gate: KEEP as-is, RELATIVISE via fold_relativise(), DROP never)")
    man = pd.read_csv(MANIFEST)
    keep = [f for f in man.loc[man.decision == "KEEP", "feature"]]
    rel = [f for f in man.loc[man.decision == "RELATIVISE", "feature"]]
    drop = [f for f in man.loc[man.decision == "DROP", "feature"]]
    # NOTE: `feats` is the feature NAME LIST for reporting only; the matrix is assembled as
    # base[keep] concat relativised(rel) below, so DROP can never enter by list arithmetic.
    feats = keep + rel

    base = pd.read_parquet(BASE_PARQUET)
    raw = pd.read_parquet(RAW_PARQUET)
    missing_keep = [c for c in keep if c not in base.columns]
    missing_rel = [c for c in rel if c not in raw.columns]
    if missing_keep or missing_rel:
        raise RuntimeError(f"missing features: keep={missing_keep} rel={missing_rel}")
    leaked = [c for c in drop if c in base.columns or c in raw.columns]
    p(f"  KEEP={len(keep)} RELATIVISE={len(rel)} -> {len(feats)} features; "
      f"DROP present anywhere: {leaked or 'none'}")
    p(f"  categoricals: {', '.join(c for c in CATS if c in feats)}")

    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    te_mask = (base["split"] == "test").to_numpy()
    tr_ships = base.loc[tr_mask, "ship_id"].reset_index(drop=True)
    te_ships = base.loc[te_mask, "ship_id"].reset_index(drop=True)
    p(f"  train={len(tr_ships)} test={len(te_ships)} unlabelled={int((base['split'] == 'unlabelled').sum())}")

    # ---------------------------------------------------------------- 2. labels + folds
    banner("2. target and folds (C1 primary folds consumed verbatim)")
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = tr_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y.isna().any():
        raise RuntimeError("train labels missing for some train ships")
    y = y.map(cls_idx).to_numpy()
    fold_map = pd.read_csv(FOLDS).set_index("ship_id")["fold"]
    folds = tr_ships.map(fold_map).to_numpy()
    if np.isnan(folds.astype(float)).any():
        raise RuntimeError("some train ships have no fold assignment")
    folds = folds.astype(int)
    p("  fold sizes: " + ", ".join(f"{k}={int((folds == k).sum())}" for k in sorted(np.unique(folds))))
    p(f"  classes: {len(classes)} · label counts: "
      + ", ".join(f"{c}={int((y == i).sum())}" for c, i in sorted(cls_idx.items(), key=lambda kv: -int((y == kv[1]).sum()))))

    # ---------------------------------------------------------------- 3. OOF loop
    banner("3. OOF predictions on the 5 C1 folds (no random split, no in-sample prediction)")
    fe1 = load_fe1_module()
    n_class = len(classes)
    labels = list(range(n_class))
    members = {"lgb_a": np.zeros((len(y), n_class)),
               "lgb_b": np.zeros((len(y), n_class)),
               "xgb": np.zeros((len(y), n_class))}

    fold_ids = sorted(np.unique(folds))
    for k in fold_ids:
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        # per-fold relativisation: AS statistics from THIS fold's training ships only,
        # BB from the label-free unlabelled+test pool. Fitted inside the fold, applied globally.
        as_train = np.zeros(len(base), dtype=bool)
        as_train[np.where(tr_mask)[0][tr_idx]] = True
        Xrel = fe1.fold_relativise(raw, as_train, rel, domain)
        X = pd.DataFrame({"__i": np.arange(len(base))})
        X = pd.concat([base[keep].reset_index(drop=True), Xrel.loc[:, rel].reset_index(drop=True)],
                      axis=1)
        Xtr_full = X.iloc[np.where(tr_mask)[0][tr_idx]]
        Xva_full = X.iloc[np.where(tr_mask)[0][va_idx]]
        Xtr, Xva = as_categorical(Xtr_full, Xva_full)
        ytr = y[tr_idx]
        wtr = balanced_weights(ytr)
        members["lgb_a"][va_idx] = fit_lgb(Xtr, ytr, wtr, n_class, leaves=15, lr=0.10, ff=0.8,
                                           subsample=0.9, min_child=20, max_bin=255)\
            .predict_proba(Xva)
        members["lgb_b"][va_idx] = fit_lgb(Xtr, ytr, wtr, n_class, leaves=31, lr=0.07, ff=0.6,
                                           subsample=0.7, min_child=40, max_bin=63)\
            .predict_proba(Xva)
        members["xgb"][va_idx] = fit_xgb(Xtr, ytr, wtr, n_class).predict_proba(Xva)
        p(f"  fold {k}: n_train={len(tr_idx)} n_val={len(va_idx)} done")

    # ---------------------------------------------------------------- 4. OOF metrics
    banner("4. OOF metrics (standard macro-F1 is the ONLY selection criterion)")
    ens = np.mean([members[m] for m in members], axis=0)
    # agreement across the three members -- the C3 clean-subset definition, reused verbatim so the
    # diagnostic is comparable with c3_metrics.csv (never used for selection).
    agree = np.sum([members[m].argmax(axis=1) == y for m in members], axis=0)
    rows = []
    for name in ("lgb_a", "lgb_b", "xgb", "ensemble"):
        P = ens if name == "ensemble" else members[name]
        pred = P.argmax(axis=1)
        row = dict(model=name, oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                   oof_accuracy=round(float((pred == y).mean()), 4), n=len(y))
        for thr in (CLEAN_SENS[0], CLEAN_MAIN, CLEAN_SENS[1]):
            given_p = P[np.arange(len(y)), y]
            m = (agree >= 2) & (given_p >= thr)
            row[f"clean_f1_p{int(thr * 100)}"] = round(macro_f1(y[m], pred[m], labels), 4) if m.any() else np.nan
            row[f"clean_n_p{int(thr * 100)}"] = int(m.sum())
            row[f"clean_frac_p{int(thr * 100)}"] = round(float(m.mean()), 4)
        rows.append(row)
    met = pd.DataFrame(rows)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    p(met.to_string(index=False))
    best = met.loc[met.oof_macro_f1.idxmax(), "model"]
    p(f"  selected on STANDARD OOF macro-F1 only: {best}")
    p("  (clean-subset macro-F1 is DIAGNOSTIC ONLY — never used for selection, tuning or training)")
    p("  NOTE: the clean-subset rule saturates here (1.0000 at p>=0.5) because no error has")
    p("        p(given) >= 0.5 — the diagnostic is reported for comparability with C3, and the")
    p("        max-probability calibration table below is the informative confidence view.")

    P_best = ens if best == "ensemble" else members[best]
    pred_best = P_best.argmax(axis=1)
    prec, rec, f1, sup = precision_recall_fscore_support(y, pred_best, labels=labels,
                                                         zero_division=0)
    per_class = pd.DataFrame({
        "class": classes, "n": sup, "precision": np.round(prec, 4),
        "recall": np.round(rec, 4), "f1": np.round(f1, 4)})
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    cm = confusion_matrix(y, pred_best, labels=labels)
    pd.DataFrame(cm, index=[f"true:{c}" for c in classes],
                 columns=[f"pred:{c}" for c in classes]).to_csv(CONFUSION_CSV,
                                                               lineterminator="\n")
    # confidence calibration (DIAGNOSTIC): the clean-subset rule saturates on this data because
    # the model almost never puts >= 0.5 on the GIVEN label when that label is not its argmax
    # (max p(given) over all errors = 0.4936), so a max-probability view is reported alongside.
    edges = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    mx = P_best.max(axis=1)
    bin_id = np.clip(np.digitize(mx, edges) - 1, 0, len(edges) - 2)
    calib = pd.DataFrame([
        dict(bin=f"[{edges[b]:.1f},{edges[b + 1]:.1f})" if b < len(edges) - 2 else f"[{edges[b]:.1f},1.0]",
             n=int((bin_id == b).sum()),
             frac=round(float((bin_id == b).mean()), 4),
             mean_max_prob=round(float(mx[bin_id == b].mean()), 4) if (bin_id == b).any() else np.nan,
             accuracy=round(float((pred_best[bin_id == b] == y[bin_id == b]).mean()), 4)
             if (bin_id == b).any() else np.nan)
        for b in range(len(edges) - 1)])
    calib.to_csv(CALIB_CSV, index=False, lineterminator="\n")
    p("  confidence calibration (max-prob bin -> accuracy), DIAGNOSTIC:")
    p(calib.to_string(index=False))

    p("  per-class:")
    p(per_class.to_string(index=False))
    p(f"  macro-F1 = {macro_f1(y, pred_best, labels):.4f} · "
      f"top-1 accuracy = {float((pred_best == y).mean()):.4f}")

    # ---------------------------------------------------------------- 5. final fit + submission
    banner("5. final model on ALL 25,000 train ships -> 15,000 test predictions")
    as_train_all = tr_mask.copy()
    Xrel_all = fe1.fold_relativise(raw, as_train_all, rel, domain)
    X_all = pd.concat([base[keep].reset_index(drop=True),
                       Xrel_all.loc[:, rel].reset_index(drop=True)], axis=1)
    Xtr_all = X_all.loc[tr_mask].reset_index(drop=True)
    Xte_all = X_all.loc[te_mask].reset_index(drop=True)
    Xtr_c, Xte_c = as_categorical(Xtr_all, Xte_all)
    w_all = balanced_weights(y)
    test_probs = {}
    if best in ("ensemble", "lgb_a"):
        test_probs["lgb_a"] = fit_lgb(Xtr_c, y, w_all, n_class, leaves=15, lr=0.10, ff=0.8,
                                      subsample=0.9, min_child=20, max_bin=255)\
            .predict_proba(Xte_c)
    if best == "ensemble":
        test_probs["lgb_b"] = fit_lgb(Xtr_c, y, w_all, n_class, leaves=31, lr=0.07, ff=0.6,
                                      subsample=0.7, min_child=40, max_bin=63)\
            .predict_proba(Xte_c)
        test_probs["xgb"] = fit_xgb(Xtr_c, y, w_all, n_class).predict_proba(Xte_c)
    P_test = np.mean(list(test_probs.values()), axis=0)
    pred_test = P_test.argmax(axis=1)

    # order the rows exactly as sample_submission does (ids only -- never its labels)
    ref_ids_all = pd.read_csv(REPO / "sample_submission.csv", usecols=["id"])["id"]
    sub = (pd.DataFrame({"id": te_ships.to_numpy(),
                         "label": [classes[i] for i in pred_test]})
           .set_index("id").reindex(ref_ids_all).reset_index())
    if sub["label"].isna().any():
        raise RuntimeError("some sample_submission ids have no test prediction")
    sub.to_csv(SUBMISSION, index=False, lineterminator="\n")
    p(f"  wrote {SUBMISSION.relative_to(REPO)}: {len(sub)} rows")

    # ---------------------------------------------------------------- 6. artifacts + validation
    banner("6. artifacts and submission validation")
    oof_df = pd.DataFrame({"ship_id": tr_ships.to_numpy(), "fold": folds, "y": y,
                           "pred": pred_best})
    for j, c in enumerate(classes):
        oof_df[f"p_{c}"] = np.round(P_best[:, j], 8)
    oof_df.to_parquet(OOF_PARQUET, index=False, compression="zstd")
    te_df = pd.DataFrame({"ship_id": te_ships.to_numpy(), "pred": pred_test})
    for j, c in enumerate(classes):
        te_df[f"p_{c}"] = np.round(P_test[:, j], 8)
    te_df.to_parquet(TEST_PARQUET, index=False, compression="zstd")
    p(f"  {OOF_PARQUET.relative_to(REPO)}: {oof_df.shape}")
    p(f"  {TEST_PARQUET.relative_to(REPO)}: {te_df.shape}")

    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    ref_ids = pd.read_csv(REPO / "sample_submission.csv", usecols=["id"])["id"]
    chk(len(sub) == 15000, f"submission row count = {len(sub)} (expected 15,000)")
    chk(list(sub.columns) == ["id", "label"], f"columns = {list(sub.columns)} (expected id,label)")
    chk(sub["id"].is_unique, "submission ids unique")
    chk(set(sub["id"]) == set(ref_ids), "submission ids == sample_submission ids")
    chk(list(sub["id"]) == list(ref_ids), "submission id ORDER matches sample_submission")
    chk(set(sub["label"]) <= set(classes), f"labels within the {len(classes)} allowed spellings")
    chk(sub["label"].notna().all() and not sub.isna().any().any(), "no NaN in submission")
    chk(all(isinstance(x, str) for x in sub["label"]), "all labels are strings")
    chk(len(oof_df) == 25000 and oof_df["ship_id"].is_unique, "OOF covers all 25,000 train ships")
    chk(int((oof_df.groupby("fold").size() == 0).sum()) == 0, "every fold produced OOF rows")
    # hard DROP assertion: the exact DROP set must be disjoint from the trained columns
    trained_cols = list(Xtr_all.columns)
    drop_hits = sorted(set(drop) & set(trained_cols))
    chk(not drop_hits, f"hard DROP guard: 0 of {len(drop)} DROP features in the trained matrix "
                       f"(hits: {drop_hits or 'none'})")
    chk(len(trained_cols) == len(keep) + len(rel),
        f"trained column count = {len(trained_cols)} == {len(keep)} KEEP + {len(rel)} RELATIVISE")
    chk(abs(P_test.sum(axis=1) - 1.0).max() < 1e-5, "test probabilities sum to 1")
    chk(abs(P_best.sum(axis=1) - 1.0).max() < 1e-5, "OOF probabilities sum to 1")
    p(f"  [INFO] submission label distribution: "
      f"{dict(sorted(sub['label'].value_counts().items(), key=lambda kv: -kv[1]))}")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
