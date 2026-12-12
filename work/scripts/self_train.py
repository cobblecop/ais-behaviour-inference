#!/usr/bin/env python
"""SELF-TRAIN — calibrated self-training on the 25k unlabelled + 15k test BB tracks.

*** LABEL DISCIPLINE (W-ST-1): train_labels.csv is read ONLY as the supervised target and the
    evaluation reference for TRAIN (AS) ships. Pseudo-labels are MODEL PREDICTIONS on the
    25,000 unlabelled + 15,000 test BB ships; the test ships are used UNLABELLED (transductive),
    never with labels. No sample_submission labels, no leaderboard, no external data, no token,
    no hand-labelling. No data file is modified. ***

Rule interpretation (documented in the report): the competition provides BB tracks without labels
for the 25k unlabelled and 15k test ships. Using their FEATURES unlabelled for transductive
pseudo-labelling is permitted; using test labels or sample_submission label values is not. The
candidate submission (if adopted) is `outputs/submission_selftrain.csv`; `outputs/submission.csv`
is never overwritten.

Protocol (E2, per outer fold k of a C1 fold scheme):
  1. TEACHER = the 3-member soft-vote ensemble (lgb_a + lgb_b + xgb, exact BASE hyperparameters,
     SEED=20261210) trained on folds != k only (class-balanced weights), predicting the 25k
     unlabelled + 15k test BB ships and fold k (the base reference).
  2. CALIBRATION = temperature scaling and per-class one-vs-rest isotonic, fitted on the
     teacher's INNER OOF predictions over the training pool (2-fold inner split; fold k labels
     never enter). ECE/NLL before/after are reported; the method with lower inner NLL is used.
  3. PSEUDO-SELECTION = per-class calibrated confidence thresholds (rare classes very high),
     class-balanced quotas (caps, never floors), total pseudo weight capped at 0.5x the labeled
     weight mass. Selection uses the calibrated teacher probabilities on unlabelled + test only.
  4. STUDENT = the same ensemble trained on folds != k (cleaned soft_conflict weights) plus the
     selected pseudo rows (hard or soft confidence weighting), evaluated on fold k's ORIGINAL
     labels.

Variants: teacher_base (uncalibrated teacher argmax, reproduces 0.3791 on primary) /
no_pseudo (cleaned ensemble) / hard / soft.

Evaluation: AS OOD macro-F1 on the C1 primary folds (screen), region + temporal (confirm),
per-class, paired ship-level bootstrap (1,000, seed 20261210) vs no_pseudo. BB has NO labels -
no BB accuracy is claimed anywhere.

Run (repo root, pinned env):  uv run work/scripts/self_train.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import (f1_score, precision_recall_fscore_support)

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

ENS_OOF = OUT / "ensemble_oof_probs.parquet"
CONF_OOF = OUT / "conflearn_oof_probs.parquet"
CONF_CLEAN = OUT / "conflearn_cleaned_labels.csv"
FOLD_FILES = {"primary": OUT / "c1_folds_primary.csv",
              "region": OUT / "c1_folds_region.csv",
              "temporal": OUT / "c1_folds_temporal.csv"}

METRICS_CSV = OUT / "self_train_metrics.csv"
PER_CLASS_CSV = OUT / "self_train_per_class.csv"
FOLD_CSV = OUT / "self_train_fold_metrics.csv"
BOOT_CSV = OUT / "self_train_bootstrap.csv"
CALIB_CSV = OUT / "self_train_calibration.csv"
SELECT_CSV = OUT / "self_train_selection.csv"
DIAG_CSV = OUT / "self_train_diagnostics.csv"
MANIFEST_CSV = OUT / "self_train_manifest.csv"
CANDIDATE = REPO / "outputs" / "submission_selftrain.csv"
TEST_PROBS = OUT / "self_train_test_probs.parquet"   # gitignored, only if adopted
LOG_PATH = OUT / "self_train_output.txt"

N_BOOT = 1000
PSEUDO_MASS_CAP = 0.5
# Pre-registered calibrated thresholds by TRAIN class size (calibrated probs are lower than raw).
THRESH_RARE, QUOTA_RARE = 0.990, 50
THRESH_MID, QUOTA_MID = 0.850, 1000
THRESH_LARGE, QUOTA_LARGE = 0.800, 2000
THRESH_FLOOR = 0.60
RARE_NAMED = ("identity_swap", "rescue_assist")
BASE_REF = 0.3791
SECTION5_REF = 0.3844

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
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def bal_w(y: np.ndarray, n_class: int) -> np.ndarray:
    y = y.astype(int)
    vc = np.bincount(y, minlength=n_class).astype(float)
    w = np.where(vc > 0, len(y) / (n_class * np.maximum(vc, 1.0)), 0.0)
    return w[y]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fit_ensemble(bm, Xtr, ytr, wtr, n_class):
    return {
        "lgb_a": bm.fit_lgb(Xtr, ytr, wtr, n_class, leaves=15, lr=0.10, ff=0.8,
                            subsample=0.9, min_child=20, max_bin=255),
        "lgb_b": bm.fit_lgb(Xtr, ytr, wtr, n_class, leaves=31, lr=0.07, ff=0.6,
                            subsample=0.7, min_child=40, max_bin=63),
        "xgb": bm.fit_xgb(Xtr, ytr, wtr, n_class),
    }


def ens_proba(models: dict, X) -> np.ndarray:
    return np.mean([m.predict_proba(X) for m in models.values()], axis=0)


def shared_categorical(bm, *frames):
    frames = [f.copy() for f in frames]
    for c in bm.CATS:
        if c not in frames[0].columns:
            continue
        for f in frames:
            f[c] = f[c].astype(int)
        uni = pd.unique(pd.concat([f[c] for f in frames]))
        dt = pd.CategoricalDtype(categories=sorted(uni))
        for f in frames:
            f[c] = f[c].astype(dt)
    return frames


# ------------------------------------------------------------------ calibration
def ece_nll(P: np.ndarray, y: np.ndarray, n_bins: int = 15):
    conf = P.max(axis=1)
    pred = P.argmax(axis=1)
    correct = (pred == y).astype(float)
    nll = float(-np.mean(np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1.0))))
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bid = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = bid == b
        if m.any():
            ece += m.mean() * abs(correct[m].mean() - conf[m].mean())
    return float(ece), nll


def temp_apply(P: np.ndarray, T: float) -> np.ndarray:
    logits = np.log(np.clip(P, 1e-12, 1.0)) / T
    logits -= logits.max(axis=1, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=1, keepdims=True)


def fit_temperature(P: np.ndarray, y: np.ndarray) -> float:
    def nll(T):
        Q = temp_apply(P, float(T))
        return float(-np.mean(np.log(np.clip(Q[np.arange(len(y)), y], 1e-12, 1.0))))

    res = minimize_scalar(nll, bounds=(0.05, 10.0), method="bounded",
                          options={"xatol": 1e-4})
    return float(res.x)


def isotonic_apply(P: np.ndarray, y: np.ndarray) -> np.ndarray:
    C = P.shape[1]
    Q = P.copy()
    for j in range(C):
        pos = (y == j)
        if pos.sum() < 30:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1.0)
        iso.fit(P[:, j], pos.astype(float))
        Q[:, j] = iso.predict(P[:, j])
    Q = np.clip(Q, 1e-9, 1.0)
    return Q / Q.sum(axis=1, keepdims=True)


# ------------------------------------------------------------------ selection
def select_pseudo(Pcal: np.ndarray, train_counts: dict, cls_idx: dict, n_class: int):
    pmax = Pcal.max(axis=1)
    arg = Pcal.argmax(axis=1)
    sel = np.zeros(len(Pcal), dtype=bool)
    rows = []
    for c, j in sorted(cls_idx.items(), key=lambda kv: kv[1]):
        n_tr = train_counts[c]
        if c in RARE_NAMED or n_tr < 150:
            t, q = THRESH_RARE, QUOTA_RARE
        elif n_tr < 1500:
            t, q = THRESH_MID, QUOTA_MID
        else:
            t, q = THRESH_LARGE, QUOTA_LARGE
        t = max(t, THRESH_FLOOR)
        cand = np.where((arg == j) & (pmax >= t))[0]
        cand = cand[np.argsort(-pmax[cand], kind="mergesort")][:q]
        sel[cand] = True
        rows.append(dict(cls=c, n_train=n_tr, threshold=t, quota=q,
                         n_confident=int(((arg == j) & (pmax >= t)).sum()),
                         n_selected=int(len(cand)),
                         mean_conf=round(float(pmax[cand].mean()), 4) if len(cand) else np.nan))
    return sel, arg, pmax, pd.DataFrame(rows)


def pseudo_weights(y_sel: np.ndarray, pmax_sel: np.ndarray, as_mass: float,
                   n_class: int, soft: bool):
    w = bal_w(y_sel, n_class)
    if soft:
        w = w * pmax_sel
    total = float(w.sum())
    s = min(1.0, PSEUDO_MASS_CAP * as_mass / total) if total > 0 else 0.0
    return w * s, s


# ------------------------------------------------------------------ inner split
def inner_masks(folds_pool: np.ndarray, y_pool: np.ndarray, n_class: int, rng):
    uf = sorted(np.unique(folds_pool).tolist())
    m0 = np.zeros(len(folds_pool), dtype=bool)
    m1 = np.zeros(len(folds_pool), dtype=bool)
    if len(uf) >= 3:
        sizes = {f: int((folds_pool == f).sum()) for f in uf}
        load = [0, 0]
        groups = [[], []]
        for f in sorted(uf, key=lambda z: (-sizes[z], z)):
            g = 0 if load[0] <= load[1] else 1
            groups[g].append(f)
            load[g] += sizes[f]
        m0 = np.isin(folds_pool, groups[0])
        m1 = np.isin(folds_pool, groups[1])
    else:
        for c in range(n_class):
            idx = np.where(y_pool == c)[0]
            if len(idx) == 0:
                continue
            rng.shuffle(idx)
            m0[idx[::2]] = True
            m1[idx[1::2]] = True
    return [m0, m1]


def bootstrap_paired(y, pred_a, pred_b, labels, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    d = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        d[i] = macro_f1(y[idx], pred_b[idx], labels) - macro_f1(y[idx], pred_a[idx], labels)
    return dict(delta=round(float(d.mean()), 5),
                lo=round(float(np.quantile(d, 0.025)), 5),
                hi=round(float(np.quantile(d, 0.975)), 5),
                p_gt_0=round(float((d > 0).mean()), 4), n_boot=n_boot, seed=seed)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    banner("SELF-TRAIN - calibrated self-training on unlabelled + test BB (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET/evaluation reference for TRAIN ships only;")
    p("        pseudo-labels are model predictions on the 25k unlabelled + 15k test BB ships;")
    p("        test is used UNLABELLED (transductive), never with labels (W-ST-1).")
    p(f"inputs: {ENS_OOF.relative_to(REPO)} md5={md5(ENS_OOF)}")
    p(f"        {CONF_CLEAN.relative_to(REPO)} md5={md5(CONF_CLEAN)}")

    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    clmod = load_module("conflearn", REPO / "work" / "scripts" / "conflearn.py")
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    labels = list(range(len(classes)))
    n_class = len(classes)
    train_counts = lab["label"].value_counts().to_dict()

    oof = pd.read_parquet(ENS_OOF)
    y = oof["y"].to_numpy().astype(int)
    P_ens = oof[[f"p_{c}" for c in classes]].to_numpy()
    clean = pd.read_csv(CONF_CLEAN).set_index("ship_id")
    p(f"  classes={n_class} ships={len(y):,} frozen 3-member ensemble OOF argmax="
      f"{macro_f1(y, P_ens.argmax(1), labels):.4f} (plain ensemble; the adopted "
      f"ensemble-add base is {BASE_REF}, live Section 5 {SECTION5_REF})")

    man = pd.read_csv(bm.MANIFEST)
    keep_cols = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel_cols = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    base = pd.read_parquet(bm.BASE_PARQUET)
    raw = pd.read_parquet(bm.RAW_PARQUET)
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    un_mask = (base["split"] == "unlabelled").to_numpy()
    te_mask = (base["split"] == "test").to_numpy()
    base_ships = base["ship_id"].to_numpy()
    fe1 = bm.load_fe1_module()
    p(f"  ships: train={int(tr_mask.sum()):,} unlabelled={int(un_mask.sum()):,} "
      f"test={int(te_mask.sum()):,} (pseudo pool = unlabelled + test, 40,000)")

    all_metrics, all_per_class, all_folds, all_boot = [], [], [], []
    all_calib, all_select, all_diag = [], [], []
    P_store = {}          # (scheme, variant) -> OOF prob matrix
    base_P_store = {}     # scheme -> teacher base OOF prob matrix

    def run_scheme(scheme: str):
        fold_map = pd.read_csv(FOLD_FILES[scheme]).set_index("ship_id")["fold"]
        folds_tr = pd.Series(base_ships[tr_mask]).map(fold_map).to_numpy().astype(int)
        n_tr = int(tr_mask.sum())
        tr_pos = np.where(tr_mask)[0]
        un_pos = np.where(un_mask)[0]
        te_pos = np.where(te_mask)[0]
        variants = ["teacher_base", "no_pseudo", "hard", "soft"]
        P_var = {v: np.zeros((n_tr, n_class)) for v in variants}
        pool_ship_ids = np.concatenate([base_ships[un_mask], base_ships[te_mask]])
        is_test_pool = np.concatenate([np.zeros(len(un_pos), dtype=bool),
                                       np.ones(len(te_pos), dtype=bool)])
        # pool ships are labelled by the CURRENT fold's teacher, so store per fold and average
        diag_fold = []
        for k in sorted(np.unique(folds_tr)):
            va = np.where(folds_tr == k)[0]
            tr = np.where(folds_tr != k)[0]
            as_train = np.zeros(len(base), dtype=bool)
            as_train[tr_pos[tr]] = True
            Xrel = fe1.fold_relativise(raw, as_train, rel_cols, domain)
            X = pd.concat([base[keep_cols].reset_index(drop=True),
                           Xrel.loc[:, rel_cols].reset_index(drop=True)], axis=1)
            Xtr_f = X.iloc[tr_pos[tr]].reset_index(drop=True)
            Xva_f = X.iloc[tr_pos[va]].reset_index(drop=True)
            Xun_f = X.iloc[un_pos].reset_index(drop=True)
            Xte_f = X.iloc[te_pos].reset_index(drop=True)
            Xtr, Xva, Xun, Xte = shared_categorical(bm, Xtr_f, Xva_f, Xun_f, Xte_f)
            Xpool = pd.concat([Xun, Xte], ignore_index=True)
            y_tr, y_va = y[tr], y[va]

            # cleaning plan on the pool only (same code path as conflearn.py; no fold-k labels)
            cl_k = clmod.confident_learning(P_ens[tr], y[tr], classes)
            plan_k = clmod.cleaning_plan(cl_k, y[tr], classes, cls_idx)
            w_clean = bal_w(y_tr, n_class) * plan_k["soft_conflict"]
            as_mass = float(w_clean.sum())

            # ---- inner OOF for calibration (pool only; fold k never enters)
            rng = np.random.default_rng(SEED + 1000 * (["primary", "region", "temporal"].index(scheme)) + k)
            masks = inner_masks(folds_tr[tr], y_tr, n_class, rng)
            inner_P = np.zeros((len(tr), n_class))
            for g, mg in enumerate(masks):
                fit_idx = np.where(~mg)[0]
                pred_idx = np.where(mg)[0]
                if len(fit_idx) == 0 or len(pred_idx) == 0:
                    continue
                mm = fit_ensemble(bm, Xtr.iloc[fit_idx].reset_index(drop=True),
                                  y_tr[fit_idx], bal_w(y_tr[fit_idx], n_class), n_class)
                inner_P[pred_idx] = ens_proba(mm, Xtr.iloc[pred_idx].reset_index(drop=True))
            ece0, nll0 = ece_nll(inner_P, y_tr)
            T = fit_temperature(inner_P, y_tr)
            P_temp = temp_apply(inner_P, T)
            eceT, nllT = ece_nll(P_temp, y_tr)
            P_iso = isotonic_apply(inner_P, y_tr)
            eceI, nllI = ece_nll(P_iso, y_tr)
            method = "isotonic" if nllI < nllT else "temperature"
            # fold-level temperature for applying to the full-pool teacher below
            all_calib.append(dict(scheme=scheme, fold=int(k), method_chosen=method,
                                  ece_before=round(ece0, 4), nll_before=round(nll0, 4),
                                  temperature=round(T, 4),
                                  ece_temperature=round(eceT, 4), nll_temperature=round(nllT, 4),
                                  ece_isotonic=round(eceI, 4), nll_isotonic=round(nllI, 4),
                                  n_inner=int(len(tr))))

            # ---- teacher on the full pool, fold k held out
            teacher = fit_ensemble(bm, Xtr, y_tr, bal_w(y_tr, n_class), n_class)
            P_teach_va = ens_proba(teacher, Xva)
            P_teach_pool = ens_proba(teacher, Xpool)
            P_var["teacher_base"][va] = P_teach_va

            # apply chosen calibration to the teacher's pool/validation predictions
            if method == "temperature":
                Pcal_pool = temp_apply(P_teach_pool, T)
                Pcal_va = temp_apply(P_teach_va, T)
            else:
                # per-class isotonic is fitted on the labelled inner OOF once and applied
                Pcal_pool = _isotonic_transfer(inner_P, y_tr, P_teach_pool)
                Pcal_va = _isotonic_transfer(inner_P, y_tr, P_teach_va)

            sel, arg_pool, pmax_pool, tbl = select_pseudo(Pcal_pool, train_counts,
                                                          cls_idx, n_class)
            tbl.insert(0, "fold", int(k))
            tbl.insert(0, "scheme", scheme)
            all_select.append(tbl)
            y_sel = arg_pool[sel]
            n_sel = int(sel.sum())
            p(f"  [{scheme} fold {k}] inner NLL {nll0:.3f}->{min(nllT, nllI):.3f} "
              f"({method}, T={T:.2f}) · pseudo {n_sel:,}/40,000 ({n_sel / 40000:.1%}) "
              f"· sel un={int(sel[~is_test_pool].sum()):,} te={int(sel[is_test_pool].sum()):,}")

            # ---- no_pseudo student (cleaned weights) and pseudo students
            student_base = fit_ensemble(bm, Xtr, y_tr, w_clean, n_class)
            P_var["no_pseudo"][va] = ens_proba(student_base, Xva)
            for v in ("hard", "soft"):
                if n_sel == 0:
                    P_var[v][va] = P_var["no_pseudo"][va]
                    continue
                w_sel, scale = pseudo_weights(y_sel, pmax_pool[sel], as_mass, n_class,
                                              soft=(v == "soft"))
                X_comb = pd.concat([Xtr, Xpool.iloc[np.where(sel)[0]]], ignore_index=True)
                y_comb = np.concatenate([y_tr, y_sel])
                w_comb = np.concatenate([w_clean, w_sel])
                stud = fit_ensemble(bm, X_comb, y_comb, w_comb, n_class)
                P_var[v][va] = ens_proba(stud, Xva)
                # diagnostics: teacher-student agreement on the pool + test shift
                P_stud_pool = ens_proba(stud, Xpool)
                agree_all = float((P_stud_pool.argmax(1) == arg_pool).mean())
                agree_sel = float((P_stud_pool.argmax(1)[sel] == arg_pool[sel]).mean()) if n_sel else np.nan
                te_stud = P_stud_pool[is_test_pool]
                te_teach = P_teach_pool[is_test_pool]
                changed = float((te_stud.argmax(1) != te_teach.argmax(1)).mean())
                kl = float(np.mean(np.sum(np.clip(te_teach, 1e-9, 1)
                                          * (np.log(np.clip(te_teach, 1e-9, 1))
                                             - np.log(np.clip(te_stud, 1e-9, 1))), axis=1)))
                diag_fold.append(dict(scheme=scheme, fold=int(k), variant=v,
                                      n_selected=n_sel, coverage=round(n_sel / 40000, 4),
                                      n_unlabelled=int(sel[~is_test_pool].sum()),
                                      n_test=int(sel[is_test_pool].sum()),
                                      mean_conf=round(float(pmax_pool[sel].mean()), 4) if n_sel else np.nan,
                                      agreement_pool=round(agree_all, 4),
                                      agreement_selected=round(agree_sel, 4) if n_sel else np.nan,
                                      test_argmax_changed=round(changed, 4),
                                      test_mean_kl=round(kl, 4),
                                      mass_scale=round(scale, 4)))
            # teacher-student agreement for the no-pseudo student too
            P_stud_pool = ens_proba(student_base, Xpool)
            agree_all = float((P_stud_pool.argmax(1) == arg_pool).mean())
            te_stud = P_stud_pool[is_test_pool]
            te_teach = P_teach_pool[is_test_pool]
            changed = float((te_stud.argmax(1) != te_teach.argmax(1)).mean())
            kl = float(np.mean(np.sum(np.clip(te_teach, 1e-9, 1)
                                      * (np.log(np.clip(te_teach, 1e-9, 1))
                                         - np.log(np.clip(te_stud, 1e-9, 1))), axis=1)))
            diag_fold.append(dict(scheme=scheme, fold=int(k), variant="no_pseudo",
                                  n_selected=n_sel, coverage=round(n_sel / 40000, 4),
                                  n_unlabelled=int(sel[~is_test_pool].sum()),
                                  n_test=int(sel[is_test_pool].sum()),
                                  mean_conf=round(float(pmax_pool[sel].mean()), 4) if n_sel else np.nan,
                                  agreement_pool=round(agree_all, 4),
                                  agreement_selected=np.nan,
                                  test_argmax_changed=round(changed, 4),
                                  test_mean_kl=round(kl, 4), mass_scale=np.nan))
            # class distribution of the selected pseudo-labels (fold k)
            vc = pd.Series([classes[j] for j in y_sel]).value_counts()
            p("    selected class distribution: " + ", ".join(f"{c}={int(n)}" for c, n in vc.items())
              if len(vc) else "    selected class distribution: none")
        all_diag.append(pd.DataFrame(diag_fold))
        return folds_tr, P_var

    for scheme in ("primary", "region", "temporal"):
        banner(f"scheme: {scheme}")
        folds_s, P_var = run_scheme(scheme)
        P_store.update({(scheme, v): P_var[v] for v in P_var})
        base_P_store[scheme] = P_var["teacher_base"]
        # metrics + per-class
        for v in ("teacher_base", "no_pseudo", "hard", "soft"):
            pred = P_var[v].argmax(1)
            f1 = macro_f1(y, pred, labels)
            all_metrics.append(dict(scheme=scheme, variant=v, oof_macro_f1=round(f1, 4),
                                    oof_top1=round(float((pred == y).mean()), 4)))
            p(f"  {scheme:8s} {v:13s} macro-F1={f1:.4f} top-1={(pred == y).mean():.4f}")
            prec, rec, f1s, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                                  zero_division=0)
            pc = pd.DataFrame({"scheme": scheme, "variant": v, "class": classes, "n": sup,
                               "precision": np.round(prec, 4), "recall": np.round(rec, 4),
                               "f1": np.round(f1s, 4)})
            all_per_class.append(pc)
            for k in sorted(np.unique(folds_s)):
                m = folds_s == k
                all_folds.append(dict(scheme=scheme, variant=v, fold=int(k), n=int(m.sum()),
                                      macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                      top1=round(float((pred[m] == y[m]).mean()), 4)))
        for v in ("hard", "soft"):
            b = bootstrap_paired(y, P_var["no_pseudo"].argmax(1), P_var[v].argmax(1), labels)
            all_boot.append(dict(scheme=scheme, variant=v, vs="no_pseudo", **b))
            p(f"  {scheme:8s} {v:13s} vs no_pseudo delta={b['delta']:+.5f} "
              f"CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt_0']}")
            b2 = bootstrap_paired(y, P_var["teacher_base"].argmax(1), P_var[v].argmax(1), labels)
            all_boot.append(dict(scheme=scheme, variant=v, vs="teacher_base", **b2))

    # ------------------------------------------------------------------ anchors
    d_base = float(np.abs(P_store[("primary", "teacher_base")]
                          - P_ens).max())
    conf = pd.read_parquet(CONF_OOF)
    pcols = [f"p_{c}" for c in classes]
    d_nop = float(np.abs(P_store[("primary", "no_pseudo")]
                         - conf[pcols].to_numpy()).max())
    p("")
    p(f"anchor: primary teacher_base vs frozen ensemble OOF max|dp|={d_base:.2e}")
    p(f"anchor: primary no_pseudo vs conflearn cleaned OOF max|dp|={d_nop:.2e}")

    # ------------------------------------------------------------------ decision
    banner("decision (AS OOD, paired bootstrap, seed 20261210)")
    met = pd.DataFrame(all_metrics)
    prim = met[met.scheme == "primary"].set_index("variant")["oof_macro_f1"]
    nop = float(prim["no_pseudo"])
    candidates = met[(met.scheme == "primary") & (met.variant.isin(["hard", "soft"]))]
    best_row = candidates.sort_values("oof_macro_f1", ascending=False).iloc[0]
    best_v = str(best_row["variant"])
    best_f1 = float(best_row["oof_macro_f1"])
    b_prim = [r for r in all_boot if r["scheme"] == "primary" and r["variant"] == best_v
              and r["vs"] == "no_pseudo"][0]
    # broad-degradation guard: region/temporal points must not collapse
    guard = []
    for scheme in ("region", "temporal"):
        rr = [r for r in all_boot if r["scheme"] == scheme and r["variant"] == best_v
              and r["vs"] == "no_pseudo"][0]
        guard.append((scheme, rr))
    no_broad = all(rr["delta"] >= -0.005 for _, rr in guard)
    adopted = bool(best_f1 - nop >= 1e-4 and b_prim["lo"] > 0 and no_broad)
    p(f"  no_pseudo={nop:.4f} best_pseudo={best_v} {best_f1:.4f} "
      f"delta={b_prim['delta']:+.5f} CI=[{b_prim['lo']:+.5f},{b_prim['hi']:+.5f}] "
      f"p>0={b_prim['p_gt_0']}")
    p(f"  adopted ensemble-add base ({BASE_REF}) and live Section 5 "
      f"({SECTION5_REF}) are external references; this task's base recipe is the "
      f"cleaned 3-member ensemble (no_pseudo={nop:.4f}, teacher_base="
      f"{float(prim['teacher_base']):.4f})")
    for scheme, rr in guard:
        p(f"  guard {scheme}: delta={rr['delta']:+.5f} CI=[{rr['lo']:+.5f},{rr['hi']:+.5f}]")
    p(f"  broad degradation guard passed={no_broad}; ADOPTED={adopted}")

    # ------------------------------------------------------------------ final artifact
    banner("final artifact")
    if not adopted:
        p("  NOT ADOPTED - no candidate submission is written; outputs/submission.csv untouched")
        cand_rows = []
    else:
        cl_full = clmod.confident_learning(P_ens, y, classes)
        plan_full = clmod.cleaning_plan(cl_full, y, classes, cls_idx)
        w_full_clean = bal_w(y, n_class) * plan_full["soft_conflict"]
        as_all = tr_mask.copy()
        Xrel = fe1.fold_relativise(raw, as_all, rel_cols, domain)
        X = pd.concat([base[keep_cols].reset_index(drop=True),
                       Xrel.loc[:, rel_cols].reset_index(drop=True)], axis=1)
        Xtr_f = X.iloc[tr_pos].reset_index(drop=True)
        Xun_f = X.iloc[un_pos].reset_index(drop=True)
        Xte_f = X.iloc[te_pos].reset_index(drop=True)
        Xtr, Xun, Xte = shared_categorical(bm, Xtr_f, Xun_f, Xte_f)
        Xpool = pd.concat([Xun, Xte], ignore_index=True)
        teacher = fit_ensemble(bm, Xtr, y, bal_w(y, n_class), n_class)
        P_pool = ens_proba(teacher, Xpool)
        prim_cal = pd.DataFrame(all_calib)
        prim_cal = prim_cal[prim_cal.scheme == "primary"]
        final_method = prim_cal["method_chosen"].mode().iloc[0]
        T = fit_temperature(P_ens, y)
        Pcal_pool = _calibrate_with_choice(inner_P=P_ens, y_inner=y, P=P_pool,
                                           method=final_method, T=T)
        p(f"  final calibration method = {final_method} (T={T:.3f}) on the full-train OOF")
        sel, arg_pool, pmax_pool, tbl = select_pseudo(Pcal_pool, train_counts, cls_idx, n_class)
        y_sel = arg_pool[sel]
        w_sel, scale = pseudo_weights(y_sel, pmax_pool[sel], float(w_full_clean.sum()),
                                      n_class, soft=(best_v == "soft"))
        X_comb = pd.concat([Xtr, Xpool.iloc[np.where(sel)[0]]], ignore_index=True)
        y_comb = np.concatenate([y, y_sel])
        w_comb = np.concatenate([w_full_clean, w_sel])
        student = fit_ensemble(bm, X_comb, y_comb, w_comb, n_class)
        P_test = ens_proba(student, Xte)
        te_ships = base_ships[te_mask]
        test_df = pd.DataFrame({"ship_id": te_ships, "pred": P_test.argmax(1)})
        for j, c in enumerate(classes):
            test_df[f"p_{c}"] = np.round(P_test[:, j], 8)
        test_df.to_parquet(TEST_PROBS, index=False, compression="zstd")
        ref_ids = pd.read_csv(REPO / "sample_submission.csv", usecols=["id"])["id"]
        sub = (pd.DataFrame({"id": te_ships, "label": [classes[j] for j in P_test.argmax(1)]})
               .set_index("id").reindex(ref_ids).reset_index())
        sub.to_csv(CANDIDATE, index=False, lineterminator="\n")
        cand_rows = [dict(artifact="candidate_submission", path=str(CANDIDATE.relative_to(REPO)),
                          rows=len(sub), md5=md5(CANDIDATE),
                          note=f"variant={best_v}; CALIBRATED SELF-TRAIN candidate; "
                               f"outputs/submission.csv untouched")]
        p(f"  wrote {CANDIDATE.relative_to(REPO)}: {len(sub)} rows (variant={best_v})")

    # ------------------------------------------------------------------ validation + saves
    banner("validation + artifact saves")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(d_base <= 1e-6, f"teacher_base reproduces the frozen ensemble OOF ({d_base:.2e})")
    chk(d_nop <= 1e-6, f"no_pseudo student reproduces the cleaned CONFLEARN OOF ({d_nop:.2e})")
    chk(int(un_mask.sum()) == 25000 and int(te_mask.sum()) == 15000,
        "pseudo pool = 25,000 unlabelled + 15,000 test; labels only from TRAIN")
    sel_all = pd.concat(all_select, ignore_index=True)
    rare_bad = sel_all[(sel_all.cls.isin(RARE_NAMED)) & (sel_all.n_selected > 0)
                       & (sel_all.threshold < THRESH_RARE - 1e-9)]
    chk(len(rare_bad) == 0, "rare classes only at their very-high calibrated threshold")
    chk(bool((sel_all.threshold >= THRESH_FLOOR - 1e-9).all()),
        f"every class threshold >= global floor {THRESH_FLOOR}")
    if adopted:
        chk(len(sub) == 15000 and list(sub.columns) == ["id", "label"],
            "candidate: 15,000 rows, id/label columns")
        chk(sub["id"].is_unique and set(sub["id"]) == set(ref_ids),
            "candidate: unique ids equal to sample_submission ids")
        chk(list(sub["id"]) == list(ref_ids), "candidate: id order matches sample_submission")
        chk(sub["label"].notna().all() and not sub.isna().any().any(), "candidate: no NaN")
        chk(set(sub["label"]) <= set(classes), f"candidate: labels within the {n_class} spellings")
    else:
        p("  [INFO] not adopted: no candidate submission to validate")

    pd.DataFrame(all_metrics).to_csv(METRICS_CSV, index=False, lineterminator="\n")
    pd.concat(all_per_class, ignore_index=True).to_csv(PER_CLASS_CSV, index=False,
                                                       lineterminator="\n")
    pd.DataFrame(all_folds).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(all_boot).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(all_calib).to_csv(CALIB_CSV, index=False, lineterminator="\n")
    sel_all.to_csv(SELECT_CSV, index=False, lineterminator="\n")
    diag_all = pd.concat(all_diag, ignore_index=True)
    diag_all.to_csv(DIAG_CSV, index=False, lineterminator="\n")
    p("")
    p("calibration summary (mean over folds, per scheme):")
    cal = pd.DataFrame(all_calib)
    p(cal.groupby("scheme")[["ece_before", "ece_temperature", "ece_isotonic",
                             "nll_before", "nll_temperature", "nll_isotonic"]]
      .mean().round(4).to_string())
    p("")
    p("selection summary (mean over folds, per scheme):")
    p(sel_all.groupby("scheme")[["n_train", "n_confident", "n_selected", "mean_conf"]]
      .mean().round(2).to_string())
    p("")
    p("diagnostics summary (mean over folds, per scheme/variant):")
    p(diag_all.groupby(["scheme", "variant"])[
        ["n_selected", "coverage", "mean_conf", "agreement_pool", "test_argmax_changed",
         "test_mean_kl"]].mean().round(4).to_string())

    man_rows = [
        dict(artifact="metrics", path=str(METRICS_CSV.relative_to(REPO)), md5=md5(METRICS_CSV)),
        dict(artifact="per_class", path=str(PER_CLASS_CSV.relative_to(REPO)),
             md5=md5(PER_CLASS_CSV)),
        dict(artifact="bootstrap", path=str(BOOT_CSV.relative_to(REPO)), md5=md5(BOOT_CSV)),
        dict(artifact="calibration", path=str(CALIB_CSV.relative_to(REPO)),
             md5=md5(CALIB_CSV)),
        dict(artifact="selection", path=str(SELECT_CSV.relative_to(REPO)),
             md5=md5(SELECT_CSV)),
        dict(artifact="diagnostics", path=str(DIAG_CSV.relative_to(REPO)),
             md5=md5(DIAG_CSV)),
    ] + cand_rows
    pd.DataFrame(man_rows).to_csv(MANIFEST_CSV, index=False, lineterminator="\n")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


def _isotonic_transfer(P_fit: np.ndarray, y_fit: np.ndarray, P_apply: np.ndarray) -> np.ndarray:
    """Fit per-class one-vs-rest isotonic on the labelled inner OOF, apply to new probabilities."""
    C = P_apply.shape[1]
    Q = P_apply.copy()
    for j in range(C):
        pos = (y_fit == j)
        if pos.sum() < 30:
            continue
        iso = IsotonicRegression(out_of_bounds="clip", y_min=1e-6, y_max=1.0)
        iso.fit(P_fit[:, j], pos.astype(float))
        Q[:, j] = iso.predict(P_apply[:, j])
    Q = np.clip(Q, 1e-9, 1.0)
    return Q / Q.sum(axis=1, keepdims=True)


def _calibrate_with_choice(inner_P, y_inner, P, method, T):
    if method == "temperature":
        return temp_apply(P, T)
    return _isotonic_transfer(inner_P, y_inner, P)


if __name__ == "__main__":
    sys.exit(main())
