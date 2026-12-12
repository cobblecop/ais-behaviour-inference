#!/usr/bin/env python
"""STAGE-B MODEL (FINAL-PUSH Stage B) — retrain the ensemble with new side-table features.

LABEL DISCIPLINE (W-FP-1 / E1-E10): train_labels.csv is the supervised target / eval reference
for TRAIN ships only. New features are label-free (built by side_tables.py from static tables and
pings with an as-of cut). No test/unlabelled labels, no sample_submission labels, no leaderboard,
no external data, no data file modified. outputs/submission.csv is NEVER overwritten; a candidate
outputs/submission_sidetables.csv is written only if a bootstrap CI excludes 0.

Model: LGBM-A (leaves15 lr.10 ff.8 sub.9 mc20 bin255), LGBM-B (leaves31 lr.07 ff.6 sub.7 mc40
bin63), XGB (200 x depth4, hist) on KEEP fe1 (53) + Group-8 embeddings (35) + new side tables (40)
features, C1 primary folds, class-balanced x CONFLEARN soft_conflict sample weights, soft-vote
mean. Then nested Section 5 per-class multipliers + rescue OVR alpha (fit on folds != k), compared
to the live 0.3844 with a paired bootstrap (1,000, seed 20261210).
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_BOOT = 1000
GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
LAMBDA = 0.02
ROUNDS = 4
ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
CATS = ("vessel_type_code", "flag_code")

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission_sidetables.csv"

METRICS_CSV = OUT / "side_tables_metrics.csv"
PER_CLASS_CSV = OUT / "side_tables_per_class.csv"
FOLD_CSV = OUT / "side_tables_fold_metrics.csv"
BOOT_CSV = OUT / "side_tables_bootstrap.csv"
PARAMS_CSV = OUT / "side_tables_params.csv"
LOG_PATH = OUT / "side_tables_output.txt"

LOG: list[str] = []


def p(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.append(line)


def banner(t):
    p("")
    p("=" * 78)
    p(t)
    p("=" * 78)


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def fit_lgb(Xtr, ytr, wtr, n_class, leaves=15, lr=0.10, ff=0.8, subsample=0.9, min_child=20,
            max_bin=255, n_est=200):
    import lightgbm as lgb
    clf = lgb.LGBMClassifier(objective="multiclass", num_class=n_class, n_estimators=n_est,
                             learning_rate=lr, num_leaves=leaves, min_child_samples=min_child,
                             colsample_bytree=ff, subsample=subsample, subsample_freq=1,
                             max_bin=max_bin, deterministic=True, force_row_wise=True,
                             num_threads=4, random_state=SEED, verbose=-1)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


def fit_xgb(Xtr, ytr, wtr, n_class):
    import xgboost as xgb
    clf = xgb.XGBClassifier(n_estimators=200, learning_rate=0.1, max_depth=4, subsample=0.9,
                            colsample_bytree=0.8, tree_method="hist", objective="multi:softprob",
                            num_class=n_class, n_jobs=4, random_state=SEED, verbosity=0)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


def main() -> int:
    t0 = time.time()
    banner("STAGE-B — retrain with new side-table features (SEED=20261210)")
    for f in (BASE_OOF, BASE_TEST, MULT, OVR, FEAT / "side_tables.parquet"):
        if not f.exists():
            p(f"MISSING input: {f}")
            return 2
        try:
            rel = f.relative_to(REPO)
        except ValueError:
            rel = f
        p(f"input : {rel} md5={md5(f)}")

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    C = len(classes)
    labels = list(range(C))
    cls_idx = {c: i for i, c in enumerate(classes)}
    j_rescue = cls_idx["rescue_assist"]

    folds_df = pd.read_csv(REPO / "work" / "kaggle" / "seq-labels" / "c1_folds_primary.csv") \
        if (REPO / "work" / "kaggle" / "seq-labels" / "c1_folds_primary.csv").exists() \
        else pd.read_csv(REPO / "work" / "reports" / "c1_folds_primary.csv")
    clean = pd.read_csv(REPO / "work" / "kaggle" / "seq-labels" / "conflearn_cleaned_labels.csv")
    man = pd.read_csv(FEAT / "fe1_feature_manifest.csv")
    keep = [f for f in man.loc[man.decision == "KEEP", "feature"]]

    base = pd.read_parquet(BASE_OOF).set_index("ship_id")
    y = base["y"].to_numpy().astype(int)
    folds = base["fold"].to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    Pb = base[[f"p_{c}" for c in classes]].to_numpy()
    tr_ships = base.index.to_numpy()
    te = pd.read_parquet(BASE_TEST).set_index("ship_id")
    te_ships = te.index.to_numpy()

    # ---- feature matrix
    fe1 = pd.read_parquet(FEAT / "fe1_base.parquet")[["ship_id"] + keep]
    g8 = pd.read_parquet(FEAT / "fe_group8.parquet")
    g8cols = [c for c in g8.columns if c not in ("ship_id", "split", "domain")]
    side = pd.read_parquet(FEAT / "side_tables.parquet")
    sidecols = [c for c in side.columns if c not in ("ship_id", "split")]
    F = fe1.merge(g8[["ship_id"] + g8cols], on="ship_id", how="left") \
          .merge(side[["ship_id"] + sidecols], on="ship_id", how="left")
    F = F.set_index("ship_id")
    for c in CATS:
        if c in F.columns:
            F[c] = F[c].fillna(-1).astype(int)
    fcols = [c for c in F.columns if c not in ("split", "domain")]
    if os.environ.get("SIDE_NO_SIDE") == "1":
        fcols = [c for c in fcols if c not in sidecols]
    p(f"features: {len(fcols)} = {len(keep)} KEEP + {len(g8cols)} group8 + "
      f"{len(sidecols) if os.environ.get('SIDE_NO_SIDE') != '1' else 0} side")

    Xtr = F.loc[tr_ships, fcols].copy()
    Xte = F.loc[te_ships, fcols].copy()
    soft = clean.set_index("ship_id")["soft_weight"].reindex(tr_ships).fillna(1.0).to_numpy(np.float32)

    if os.environ.get("SIDE_SMOKE") == "1":
        rng0 = np.random.default_rng(SEED)
        idx = np.sort(rng0.choice(len(tr_ships), size=min(3000, len(tr_ships)), replace=False))
        tr_ships = tr_ships[idx]
        y, folds, Pb, soft = y[idx], folds[idx], Pb[idx], soft[idx]
        Xtr = Xtr.iloc[idx]
        fold_ids = fold_ids[:2]
        p(f"  SMOKE subset: train={len(tr_ships)} folds={fold_ids}")

    def balanced(ytr):
        vc = np.bincount(ytr, minlength=C).astype(float)
        return np.where(vc > 0, len(ytr) / (C * np.maximum(vc, 1.0)), 0.0)[ytr]

    # ---- OOF across folds (3 members), soft-vote
    members = {
        "lgb_a": dict(kind="lgb", leaves=15, lr=0.10, ff=0.8, subsample=0.9, min_child=20, max_bin=255),
        "lgb_b": dict(kind="lgb", leaves=31, lr=0.07, ff=0.6, subsample=0.7, min_child=40, max_bin=63),
        "xgb": dict(kind="xgb"),
    }
    P_oof = {m: np.zeros((len(y), C), dtype=np.float32) for m in members}
    P_te = {m: np.zeros((len(te_ships), C), dtype=np.float32) for m in members}
    for k in fold_ids:
        va = folds == k
        tr = folds != k
        w = balanced(y[tr]) * soft[tr]
        Xa, Xv = Xtr[tr], Xtr[va]
        for name, cfg in members.items():
            if cfg["kind"] == "lgb":
                clf = fit_lgb(Xa, y[tr], w, C, leaves=cfg["leaves"], lr=cfg["lr"],
                              ff=cfg["ff"], subsample=cfg["subsample"],
                              min_child=cfg["min_child"], max_bin=cfg["max_bin"])
            else:
                clf = fit_xgb(Xa, y[tr], w, C)
            P_oof[name][va] = clf.predict_proba(Xv)
            P_te[name] += clf.predict_proba(Xte) / len(fold_ids)
        p(f"  fold {k} done ({time.time() - t0:.0f}s)")

    Pen_oof = np.mean([P_oof[m] for m in members], axis=0)
    Pen_te = np.mean([P_te[m] for m in members], axis=0)
    ens_f1 = f1_score(y, Pen_oof.argmax(1), labels=labels, average="macro", zero_division=0)
    p(f"new ensemble (3-member soft-vote) OOF macro-F1={ens_f1:.4f} (base ensemble 0.3791)")
    if os.environ.get("SIDE_ABLATE") == "1":
        p(f"ABLATION soft-vote OOF macro-F1={ens_f1:.4f} "
          f"(side features {'OFF' if os.environ.get('SIDE_NO_SIDE') == '1' else 'ON'})")
        return 0

    # ---- baseline Section 5 reconstruction (0.3844) for a fair paired bootstrap
    mult = pd.read_csv(MULT)
    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[tr_ships, "ovr_rescue_assist"].to_numpy(float)
    P_s5 = np.zeros_like(Pb)
    for _, row in mult[mult["fold"].astype(str).str.isdigit()].iterrows():
        k = int(row["fold"])
        wv = np.array([float(row[c]) for c in classes])
        a = float(row["rescue_alpha"])
        m = folds == k
        S = Pb[m] * wv[None, :]
        S[:, j_rescue] += a * s_rescue[m]
        P_s5[m] = S

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    base_s5_f1 = macro(P_s5.argmax(1))
    p(f"baseline Section5 reconstructed OOF={base_s5_f1:.4f} (expect 0.3844)")

    # ---- nested Section 5 tuning on the NEW ensemble (per-class multipliers + rescue alpha)
    banner("nested Section 5 per-class multipliers + rescue alpha on the new ensemble")
    P_new = np.zeros_like(Pen_oof)
    params = []
    for k in fold_ids:
        pool = folds != k
        va = folds == k
        yp = y[pool]
        w = np.ones(C)
        alpha = 0.0

        def score_of(wv, a, rows):
            S = Pen_oof[rows] * wv[None, :]
            S[:, j_rescue] += a * s_rescue[rows]
            return macro(S.argmax(1), y[rows]) - LAMBDA * float(np.sum(np.log(wv) ** 2))

        best = score_of(w, alpha, pool)
        for _ in range(ROUNDS):
            for c in range(C):
                cand = [(g, score_of(np.where(np.arange(C) == c, g, w), alpha, pool)) for g in GRID]
                w[c] = max(cand, key=lambda t: t[1])[0]
                best = max(best, max(cand, key=lambda t: t[1])[1])
            for a in ALPHA_GRID:
                s = score_of(w, a, pool)
                if s > best:
                    best, alpha = s, float(a)
        S = Pen_oof[va] * w[None, :]
        S[:, j_rescue] += alpha * s_rescue[va]
        P_new[va] = S
        params.append(dict(fold=int(k), alpha=alpha,
                           w=";".join(f"{c}={w[i]:.3f}" for i, c in enumerate(classes)),
                           pool_obj=round(best, 5)))
        p(f"  fold {k}: alpha={alpha} mean_w={w.mean():.3f}")

    new_f1 = macro(P_new.argmax(1))
    p(f"new ensemble + Section5 nested OOF={new_f1:.4f} "
      f"(baseline Section5 {base_s5_f1:.4f}, delta {new_f1 - base_s5_f1:+.4f})")

    # ---- paired bootstrap vs baseline Section 5
    rng = np.random.default_rng(SEED)
    pnew = P_new.argmax(1)
    ps5 = P_s5.argmax(1)
    d = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        d[i] = macro(pnew[idx], y[idx]) - macro(ps5[idx], y[idx])
    b = dict(comparison="side_tables_section5_vs_baseline_section5",
             delta=round(new_f1 - base_s5_f1, 5),
             lo=round(float(np.quantile(d, 0.025)), 5),
             hi=round(float(np.quantile(d, 0.975)), 5),
             p_gt0=round(float((d > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)
    p(f"bootstrap vs baseline Section5: delta={b['delta']:+.5f} "
      f"CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt0']}")
    adopted = bool(new_f1 > base_s5_f1 and b["lo"] > 0)
    p(f"adopted={adopted}")

    # ---- per-class
    _, _, f1_b, sup = precision_recall_fscore_support(y, ps5, labels=labels, zero_division=0)
    _, _, f1_n, _ = precision_recall_fscore_support(y, pnew, labels=labels, zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_s5_f1=np.round(f1_b, 4), new_s5_f1=np.round(f1_n, 4)))
    per_class["delta"] = np.round(f1_n - f1_b, 4)

    # ---- candidate submission
    if adopted:
        banner("adopted -> candidate outputs/submission_sidetables.csv (submission safe)")
        te_df = te.copy()
        s_res_te = ovr.loc[te_ships, "ovr_rescue_assist"].to_numpy(float)
        med_w = np.array([np.median([float(dict(kv.split("=") for kv in r["w"].split(";"))[c])
                                     for r in params]) for c in classes])
        med_a = float(np.median([r["alpha"] for r in params]))
        S = Pen_te * med_w[None, :]
        S[:, j_rescue] += med_a * s_res_te
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te_ships).reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)}")
    else:
        p("not adopted -> no candidate submission written")

    # ---- artifacts
    pd.DataFrame([dict(model="ensemble_add_weighted_section5", oof_macro_f1=round(base_s5_f1, 4)),
                  dict(model="new_ensemble_softvote", oof_macro_f1=round(ens_f1, 4)),
                  dict(model="new_ensemble_section5_nested", oof_macro_f1=round(new_f1, 4)),
                  dict(model="adopted", oof_macro_f1=float(adopted))]).to_csv(
        METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fold_rows = [dict(fold=r["fold"], alpha=r["alpha"],
                      s5=round(macro(P_s5[folds == r["fold"]].argmax(1), y[folds == r["fold"]]), 4),
                      new=round(macro(P_new[folds == r["fold"]].argmax(1), y[folds == r["fold"]]), 4))
                 for r in params]
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame([b]).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(params).to_csv(PARAMS_CSV, index=False, lineterminator="\n")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    p(f"wall clock {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
