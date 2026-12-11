#!/usr/bin/env python
"""SMOTE-ENS — retrain the Section 5 ensemble with fold-internal SMOTE + cleaned data.

LABEL DISCIPLINE (W-SMOTE-ENS-1): train_labels.csv is the supervised target/evaluation reference
for TRAIN ships only. No label-derived feature. No test/unlabelled labels, no sample_submission
label values, no leaderboard, no external data. No data file is modified.

HARD RULE (resampling): SMOTE is fit and applied ONLY on each outer C1 fold's TRAINING rows
(`folds != k`); validation rows are never resampled/synthesised and never seen by the sampler.
Test ships are never resampled. Per-fold synthetic counts are reported.

CV: outer = `work/reports/c1_folds_primary.csv` (split_type == primary_sgkf). No random split.
Fixed sampler params (no inner split needed): SMOTE k_neighbors=5, each non-protected class below
the cap oversampled to CAP=30% of the training-fold majority count; identity_swap and
rescue_assist are never synthesised. Real rows carry balanced_weights(ytr) * soft_conflict;
synthetic rows carry weight 1.0.

Members (the Section 5 set, fixed deterministic configs, no outer early stopping):
  LGBM-A (15 leaves/lr .10/ff .8/sub .9), LGBM-B (31/.07/.6/.7), XGBoost (200 x depth 4),
  CatBoost (500 iters, depth 6, lr .08, Bernoulli .9), SEED=20261210.

A/B/C: A = live Section 5 nested OOF (0.3844); B = SMOTE ensemble + Section 5 nested tuning
(per-class multipliers + rescue alpha fitted on folds != k, median test rule); C = B + sequence
rescue-only selective blend (sequence probability for rescue_assist only, beta/w fitted on
folds != k). Adoption: C > A with a paired-bootstrap CI (1,000, seed 20261210) excluding 0.
A candidate outputs/submission_smote_ens.csv is written only when adopted; outputs/submission.csv
is NEVER touched.

Run (repo root): uv run work/scripts/smote_ensemble.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEQ_DIR = REPO / "work" / "kaggle" / "seq-out"
SEED = 20261210
N_BOOT = 1000
CAP = 0.30
K_NEIGHBORS = 5
PROTECTED = {"identity_swap", "rescue_assist"}

GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)          # per-class multiplier grid
LAMBDA = 0.02                                            # log-space L2 shrinkage
ROUNDS = 4
ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)              # rescue OVR boost
BETA_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)     # sequence blend weight
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)       # CatBoost nested blend weight

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
CLEAN = OUT / "conflearn_cleaned_labels.csv"
FOLDS_CSV = OUT / "c1_folds_primary.csv"
SEQ_OOF = SEQ_DIR / "seq_oof_probs.parquet"
SEQ_TEST = SEQ_DIR / "seq_test_probs.parquet"
FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"

METRICS_CSV = OUT / "smote_ens_metrics.csv"
PER_CLASS_CSV = OUT / "smote_ens_per_class.csv"
FOLD_CSV = OUT / "smote_ens_fold_metrics.csv"
BOOT_CSV = OUT / "smote_ens_bootstrap.csv"
SYNTH_CSV = OUT / "smote_ens_synthetic.csv"
PARAMS_CSV = OUT / "smote_ens_params.csv"
LOG_PATH = OUT / "smote_ens_output.txt"
SUB = REPO / "outputs" / "submission_smote_ens.csv"

CB_PARAMS = dict(iterations=500, depth=6, learning_rate=0.08, l2_leaf_reg=3.0,
                 bootstrap_type="Bernoulli", subsample=0.9, loss_function="MultiClass",
                 random_seed=SEED, thread_count=4, allow_writing_files=False, verbose=False)
MEMBERS = ("lgb_a", "lgb_b", "xgb", "cat")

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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_catboost(Xtr, y, w, cat_cols):
    from catboost import CatBoostClassifier

    Xtr = Xtr.copy()
    for c in cat_cols:
        Xtr[c] = Xtr[c].astype("string").fillna("__NA__").astype(str)
    clf = CatBoostClassifier(**CB_PARAMS)
    clf.fit(Xtr, y.astype(int), cat_features=cat_cols if cat_cols else None, sample_weight=w)
    return clf


def main() -> int:
    t0 = time.time()
    banner("SMOTE-ENS — fold-internal SMOTE ensemble + Section 5 tuning + seq rescue-only")
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = bm.load_fe1_module()
    for f in (BASE_OOF, BASE_TEST, MULT, OVR, CLEAN, FOLDS_CSV, SEQ_OOF, SEQ_TEST,
              FE1_BASE, FE1_RAW, FE1_MANIFEST):
        if not f.exists():
            p(f"MISSING input: {f}")
            return 2
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    # ---------------------------------------------------------------- 1. features / target
    man = pd.read_csv(FE1_MANIFEST)
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    drop = set(man.loc[man.decision == "DROP", "feature"])
    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    tr_pos = np.where(tr_mask)[0]
    ships_tr = base.loc[tr_mask, "ship_id"].to_numpy()

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    C = len(classes)
    labels = list(range(C))
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = lab.set_index("ship_id")["label"].map(cls_idx).reindex(ships_tr).to_numpy().astype(int)
    folds_df = pd.read_csv(FOLDS_CSV)
    assert set(folds_df["split_type"]) == {"primary_sgkf"}, \
        "outer CV must be the C1 primary StratifiedGroupKFold folds"
    folds = folds_df.set_index("ship_id")["fold"].reindex(ships_tr).to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    assert fold_ids == [0, 1, 2, 3, 4], f"expected 5 C1 primary folds, got {fold_ids}"
    clean = pd.read_csv(CLEAN).set_index("ship_id").loc[ships_tr]
    assert (clean["chosen_variant"] == "soft_conflict").all()
    assert (clean["fold"].to_numpy() == folds).all()
    soft = clean["soft_weight"].to_numpy().astype(float)
    p(f"outer CV: c1_folds_primary (primary_sgkf), folds={fold_ids}, train={len(y)}, classes={C}")
    p("rare counts: " + ", ".join(f"{c}={int((y == cls_idx[c]).sum())}" for c in
                                  ("identity_swap", "rescue_assist", "sanctions_tanker",
                                   "gps_spoofing", "mpa_fishing", "unlicensed_fishing")))

    from imblearn.over_sampling import SMOTE

    def fold_matrix(as_train):
        xr = fe1.fold_relativise(raw, as_train, rel, domain)
        X = pd.concat([base[keep].reset_index(drop=True),
                       xr.loc[:, rel].reset_index(drop=True)], axis=1)
        assert not [c for c in X.columns if c in drop], "DROP feature reached the matrix"
        return X

    def impute_fit(X):
        return X.median(numeric_only=True).fillna(0.0)

    def impute_apply(X, med, cat_cols):
        X = X.copy()
        for c in X.columns:
            if X[c].isna().any():
                X[c] = X[c].fillna(med.get(c, 0.0) if c not in cat_cols else 0.0)
        return X

    def smote_fold(Xtr, ytr):
        counts = np.bincount(ytr, minlength=C)
        cap_n = int(CAP * int(counts.max()))
        strategy = {j: cap_n for j in range(C)
                    if counts[j] > 0 and counts[j] < cap_n and classes[j] not in PROTECTED}
        sampler = SMOTE(k_neighbors=K_NEIGHBORS, sampling_strategy=strategy, random_state=SEED)
        Xn = Xtr.astype(float)
        Xs, ys = sampler.fit_resample(Xn, ytr)
        # rebuild shared categorical dtypes (SMOTE interpolates the codes; snap to known values)
        Xs = pd.DataFrame(Xs, columns=Xtr.columns)
        for c in bm.CATS:
            if c not in Xs.columns:
                continue
            dt = Xtr[c].dtype
            cats_sorted = np.array(sorted(dt.categories))
            vals = Xs[c].to_numpy()
            idx = np.clip(np.searchsorted(cats_sorted, vals), 0, len(cats_sorted) - 1)
            Xs[c] = pd.Categorical(cats_sorted[idx], dtype=dt)
        return Xs, ys, strategy

    def fit_members(Xs, ys, w, cat_cols):
        return {
            "lgb_a": bm.fit_lgb(Xs, ys, w, C, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                                min_child=20, max_bin=255),
            "lgb_b": bm.fit_lgb(Xs, ys, w, C, leaves=31, lr=0.07, ff=0.6, subsample=0.7,
                                min_child=40, max_bin=63),
            "xgb": bm.fit_xgb(Xs, ys, w, C),
            "cat": fit_catboost(Xs, ys, w, cat_cols),
        }

    def predict_members(models, Xva, cat_cols):
        Xva_c = Xva.copy()
        for c in cat_cols:
            Xva_c[c] = Xva_c[c].astype("string").fillna("__NA__").astype(str)
        out = {}
        for name in MEMBERS:
            out[name] = (models[name].predict_proba(Xva_c) if name == "cat"
                         else models[name].predict_proba(Xva))
        return out

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    # ---------------------------------------------------------------- 2. outer CV fits
    banner("2. fold-internal SMOTE ensemble (sampler fit on folds != k only)")
    P_member = {m: np.zeros((len(y), C)) for m in MEMBERS}
    synth_rows = []
    for k in fold_ids:
        as_train = np.zeros(len(base), dtype=bool)
        as_train[tr_pos[folds != k]] = True
        Xf = fold_matrix(as_train)
        tr = folds != k
        va = folds == k
        Xtr, Xva = bm.as_categorical(Xf.iloc[tr_pos[tr]].reset_index(drop=True),
                                     Xf.iloc[tr_pos[va]].reset_index(drop=True))
        cat_cols = [c for c in bm.CATS if c in Xtr.columns]
        med = impute_fit(Xtr)
        Xtr = impute_apply(Xtr, med, cat_cols)
        Xva = impute_apply(Xva, med, cat_cols)
        ytr = y[tr]
        Xs, ys, strategy = smote_fold(Xtr, ytr)
        n_synth = len(ys) - len(ytr)
        w = np.concatenate([bm.balanced_weights(ytr) * soft[tr], np.ones(n_synth)])
        counts_before = np.bincount(ytr, minlength=C)
        counts_after = np.bincount(ys, minlength=C)
        models = fit_members(Xs, ys, w, cat_cols)
        Pk = predict_members(models, Xva, cat_cols)
        for m in MEMBERS:
            P_member[m][va] = Pk[m]
        gen = counts_after - counts_before
        synth_rows.append(dict(
            fold=int(k), n_train=int(len(ytr)), n_synth=int(n_synth),
            synth_ratio=round(n_synth / max(len(ytr), 1), 4),
            strategy=";".join(f"{classes[j]}->{t}" for j, t in sorted(strategy.items())),
            generated_by_class=";".join(f"{classes[j]}:{int(gen[j])}" for j in range(C)
                                        if gen[j] > 0)))
        p(f"  fold {k}: real={int(tr.sum())} synthetic={n_synth} "
          f"({n_synth / max(len(ytr), 1):.3f} of train); members fitted")

    P3 = np.mean([P_member["lgb_a"], P_member["lgb_b"], P_member["xgb"]], axis=0)
    P_cat = P_member["cat"]
    P_eq4 = np.mean([P_member[m] for m in MEMBERS], axis=0)

    # nested CatBoost add weight, exactly the Section 5 base structure (fitted on folds != k)
    P_ens = np.zeros_like(P3)
    cat_w = np.zeros(len(fold_ids))
    for i, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        f1s = [macro(((1.0 - w) * P3[pool] + w * P_cat[pool]).argmax(1), y[pool])
               for w in W_GRID]
        wk = float(W_GRID[int(np.argmax(f1s))])
        cat_w[i] = wk
        P_ens[va] = (1.0 - wk) * P3[va] + wk * P_cat[va]
        p(f"  fold {k}: nested cat weight={wk:.2f}")
    p(f"SMOTE ens argmax OOF   = {macro(P_ens.argmax(1)):.4f}  (nested cat-weight blend)")
    p(f"SMOTE ens eq4 argmax   = {macro(P_eq4.argmax(1)):.4f}  (equal 4-way soft-vote, reference)")

    # ---------------------------------------------------------------- 3. Section 5 tuning
    banner("3. Section 5 nested tuning on the SMOTE ensemble (multipliers + rescue alpha)")
    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[ships_tr, "ovr_rescue_assist"].to_numpy(float)
    j_rescue = cls_idx["rescue_assist"]

    def fit_multipliers(yt, Pt, sr):
        w = np.ones(C)
        alpha = 0.0

        def score_of(wv, av):
            S = Pt * wv
            S[:, j_rescue] = S[:, j_rescue] + av * sr
            return macro(S.argmax(1), yt) - LAMBDA * float(np.sum(np.log(wv) ** 2))

        best = score_of(w, alpha)
        for _ in range(ROUNDS):
            for c in range(C):
                cand = [(g, score_of(np.where(np.arange(C) == c, g, w), alpha)) for g in GRID]
                g_best, s_best = max(cand, key=lambda t: t[1])
                w[c] = g_best
                best = max(best, s_best)
            for a in ALPHA_GRID:
                s = score_of(w, a)
                if s > best:
                    best, alpha = s, a
        return w, alpha, best

    W = np.zeros((len(fold_ids), C))
    ALPHA = np.zeros(len(fold_ids))
    P_BS = np.zeros_like(P_ens)
    for i, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        w_k, a_k, _ = fit_multipliers(y[pool], P_ens[pool], s_rescue[pool])
        W[i] = w_k
        ALPHA[i] = a_k
        S = P_ens[va] * w_k
        S[:, j_rescue] += a_k * s_rescue[va]
        P_BS[va] = S
        p(f"  fold {k}: raw={macro(P_ens[va].argmax(1), y[va]):.4f} "
          f"tuned={macro(S.argmax(1), y[va]):.4f} rescue_alpha={a_k}")
    B_f1 = macro(P_BS.argmax(1))
    p(f"B = SMOTE ensemble + Section 5 tuning, nested OOF macro-F1 = {B_f1:.4f}")

    # ---------------------------------------------------------------- 4. seq rescue-only
    banner("4. sequence rescue-only selective blend (rescue_assist column only)")
    seq = pd.read_parquet(SEQ_OOF).set_index("ship_id").reindex(ships_tr)
    assert not seq[[f"p_{c}" for c in classes]].isna().any().any()
    P_seq = seq[[f"p_{c}" for c in classes]].to_numpy(float)

    P_CS = P_BS.copy()
    res_params = []
    for k in fold_ids:
        pool = folds != k
        va = folds == k
        best = (-1.0, 0.0, 0.0)
        for beta in BETA_GRID:
            for w in GRID:
                S = P_ens[pool].copy()
                S[:, j_rescue] = w * ((1.0 - beta) * P_ens[pool][:, j_rescue]
                                      + beta * P_seq[pool][:, j_rescue])
                f1 = macro(S.argmax(1), y[pool])
                if f1 > best[0]:
                    best = (f1, float(beta), float(w))
        _, beta_k, w_k = best
        res_params.append((int(k), beta_k, w_k))
        S = P_CS[va].copy()
        S[:, j_rescue] = w_k * ((1.0 - beta_k) * P_ens[va][:, j_rescue]
                                + beta_k * P_seq[va][:, j_rescue])
        P_CS[va] = S
        p(f"  fold {k}: rescue beta={beta_k:.1f} w={w_k:.2f}")
    C_f1 = macro(P_CS.argmax(1))
    p(f"C = B + sequence rescue-only, nested OOF macro-F1 = {C_f1:.4f}")

    # ---------------------------------------------------------------- 5. comparators
    banner("5. comparators — live Section 5 (0.3844), seq rescue-only (0.3879)")
    mult = pd.read_csv(MULT)
    # reconstruct live Section 5 from the frozen base probability artifact
    bdf = pd.read_parquet(BASE_OOF).set_index("ship_id").loc[ships_tr]
    Pb_base = bdf[[f"p_{c}" for c in classes]].to_numpy(float)
    P_S5 = np.zeros_like(Pb_base)
    for _, row in mult[mult["fold"].astype(str).str.isdigit()].iterrows():
        k = int(row["fold"])
        wv = np.array([float(row[c]) for c in classes])
        a = float(row["rescue_alpha"])
        m = folds == k
        S = Pb_base[m] * wv
        S[:, j_rescue] += a * s_rescue[m]
        P_S5[m] = S
    A_f1 = macro(P_S5.argmax(1))
    p(f"A = live Section 5 reconstructed nested OOF = {A_f1:.4f} (expect 0.3844)")
    assert abs(A_f1 - 0.3844) < 5e-4, f"Section 5 baseline reconstruction drift: {A_f1}"
    p(f"B = SMOTE ensemble + Section 5 tuning          = {B_f1:.4f} "
      f"(delta vs A {B_f1 - A_f1:+.4f})")
    p(f"C = B + seq rescue-only                        = {C_f1:.4f} "
      f"(delta vs A {C_f1 - A_f1:+.4f}; seq rescue-only reference 0.3879)")

    # ---------------------------------------------------------------- 6. bootstrap / adoption
    banner("6. paired bootstrap (1,000, seed 20261210) + adoption rule")
    rng = np.random.default_rng(SEED)
    predA, predB, predC = P_S5.argmax(1), P_BS.argmax(1), P_CS.argmax(1)
    dB = np.empty(N_BOOT)
    dC = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        mA = macro(predA[idx], y[idx])
        dB[i] = macro(predB[idx], y[idx]) - mA
        dC[i] = macro(predC[idx], y[idx]) - mA
    boot_rows = [
        dict(comparison="B_smote_ens_vs_section5", delta=round(B_f1 - A_f1, 5),
             lo=round(float(np.quantile(dB, 0.025)), 5),
             hi=round(float(np.quantile(dB, 0.975)), 5),
             p_gt0=round(float((dB > 0).mean()), 3), n_boot=N_BOOT, seed=SEED),
        dict(comparison="C_smote_ens_seq_rescue_vs_section5", delta=round(C_f1 - A_f1, 5),
             lo=round(float(np.quantile(dC, 0.025)), 5),
             hi=round(float(np.quantile(dC, 0.975)), 5),
             p_gt0=round(float((dC > 0).mean()), 3), n_boot=N_BOOT, seed=SEED),
    ]
    for r in boot_rows:
        p(f"  {r['comparison']}: delta={r['delta']:+.5f} "
          f"CI=[{r['lo']:+.5f},{r['hi']:+.5f}] p>0={r['p_gt0']}")
    adopted = bool(C_f1 > A_f1 and boot_rows[1]["lo"] > 0)
    p(f"adoption rule (C > {A_f1:.4f} and CI lo > 0): adopted={adopted}")

    # ---------------------------------------------------------------- 7. artifacts
    _, _, f1a, sup = precision_recall_fscore_support(y, predA, labels=labels, zero_division=0)
    _, _, f1b, _ = precision_recall_fscore_support(y, predB, labels=labels, zero_division=0)
    _, _, f1c, _ = precision_recall_fscore_support(y, predC, labels=labels, zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  section5_f1=np.round(f1a, 4), smote_ens_f1=np.round(f1b, 4),
                                  smote_ens_seq_f1=np.round(f1c, 4)))
    per_class["delta_B_vs_A"] = np.round(f1b - f1a, 4)
    per_class["delta_C_vs_A"] = np.round(f1c - f1a, 4)
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")

    fold_rows = []
    for i, k in enumerate(fold_ids):
        m = folds == k
        fold_rows.append(dict(fold=int(k), cat_weight=cat_w[i], rescue_alpha=ALPHA[i],
                              rescue_beta=res_params[i][1], rescue_w=res_params[i][2],
                              A_section5=round(macro(predA[m], y[m]), 4),
                              B_smote_ens=round(macro(predB[m], y[m]), 4),
                              C_smote_ens_seq=round(macro(predC[m], y[m]), 4)))
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(synth_rows).to_csv(SYNTH_CSV, index=False, lineterminator="\n")

    metrics = pd.DataFrame([
        dict(model="A_section5_live_nested", oof_macro_f1=round(A_f1, 4),
             oof_top1=round(float((predA == y).mean()), 4)),
        dict(model="smote_ens_argmax_raw", oof_macro_f1=round(macro(P_ens.argmax(1)), 4),
             oof_top1=round(float((P_ens.argmax(1) == y).mean()), 4)),
        dict(model="smote_ens_equal4_argmax_raw", oof_macro_f1=round(macro(P_eq4.argmax(1)), 4),
             oof_top1=round(float((P_eq4.argmax(1) == y).mean()), 4)),
        dict(model="B_smote_ens_section5_tuned", oof_macro_f1=round(B_f1, 4),
             oof_top1=round(float((predB == y).mean()), 4)),
        dict(model="C_smote_ens_seq_rescue", oof_macro_f1=round(C_f1, 4),
             oof_top1=round(float((predC == y).mean()), 4)),
        dict(model="adopted", oof_macro_f1=float(adopted), oof_top1=np.nan),
    ])
    metrics.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    params = [dict(fold=r["fold"], cat_weight=r["cat_weight"], rescue_alpha=r["rescue_alpha"],
                   rescue_beta=r["rescue_beta"], rescue_w=r["rescue_w"],
                   **{c: round(W[i, j], 4) for j, c in enumerate(classes)})
              for i, r in enumerate(fold_rows)]
    params.append(dict(fold="median", cat_weight=float(np.median(cat_w)),
                       rescue_alpha=float(np.median(ALPHA)),
                       rescue_beta=float(np.median([r[1] for r in res_params])),
                       rescue_w=float(np.median([r[2] for r in res_params])),
                       **{c: round(float(np.median(W[:, j])), 4) for j, c in enumerate(classes)}))
    pd.DataFrame(params).to_csv(PARAMS_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 8. candidate
    if adopted:
        banner("7. adopted -> candidate outputs/submission_smote_ens.csv (submission.csv safe)")
        te = pd.read_parquet(BASE_TEST).set_index("ship_id")
        as_all = tr_mask.copy()
        Xall = fold_matrix(as_all)
        Xtr_all, Xte_all = bm.as_categorical(Xall.iloc[tr_pos].reset_index(drop=True),
                                             Xall.iloc[np.where(~tr_mask)[0]]
                                             .reset_index(drop=True))
        cat_cols = [c for c in bm.CATS if c in Xtr_all.columns]
        med_all = impute_fit(Xtr_all)
        Xtr_all = impute_apply(Xtr_all, med_all, cat_cols)
        Xte_all = impute_apply(Xte_all, med_all, cat_cols)
        Xs, ys, _ = smote_fold(Xtr_all, y)
        n_synth = len(ys) - len(y)
        w = np.concatenate([bm.balanced_weights(y) * soft, np.ones(n_synth)])
        p(f"  full-train SMOTE: real={len(y)} synthetic={n_synth}")
        models = fit_members(Xs, ys, w, cat_cols)
        Pt = predict_members(models, Xte_all, cat_cols)
        w_cat = float(np.median(cat_w))
        Q3 = np.mean([Pt["lgb_a"], Pt["lgb_b"], Pt["xgb"]], axis=0)
        Q = (1.0 - w_cat) * Q3 + w_cat * Pt["cat"]
        med_row = params[-1]
        wv = np.array([float(med_row[c]) for c in classes])
        alpha = float(med_row["rescue_alpha"])
        beta = float(med_row["rescue_beta"])
        w_res = float(med_row["rescue_w"])
        S = Q * wv
        S[:, j_rescue] += alpha * ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        seq_te = pd.read_parquet(SEQ_TEST).set_index("ship_id").reindex(te.index)
        assert not seq_te[[f"p_{c}" for c in classes]].isna().any().any()
        Qs = seq_te[[f"p_{c}" for c in classes]].to_numpy(float)
        S[:, j_rescue] = w_res * ((1.0 - beta) * Q[:, j_rescue] + beta * Qs[:, j_rescue])
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te.index.to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)}: {sub.shape}; "
          f"distribution {sub['label'].value_counts().to_dict()}")
    else:
        p("not adopted -> no candidate submission written; outputs/submission.csv untouched")

    p("")
    p(f"A={A_f1:.4f} B={B_f1:.4f} C={C_f1:.4f} adopted={adopted} "
      f"wall={time.time() - t0:.0f}s")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
