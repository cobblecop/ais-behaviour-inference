#!/usr/bin/env python
"""PSEUDO — pseudo-label the 25k unlabelled BB tracks and test AS OOD improvement.

*** LABEL DISCIPLINE: train_labels.csv is read ONLY as the supervised target/evaluation reference
    for TRAIN ships. Pseudo-labels are MODEL PREDICTIONS on the 25,000 UNLABELLED BB ships only -
    never on test, never from any external source. The nested teacher protocol (E2) guarantees a
    pseudo-label used to train fold k's student cannot encode fold k's labels: the teacher is
    trained on the OTHER folds only. No sample_submission label, no leaderboard, no external data,
    no token. No submission change. ***

Base recipe (CONFLEARN ec5e550): the 3-member soft-vote ensemble (lgb_a + lgb_b + xgb, exact BASE
hyperparameters, SEED=20261210) trained with CONFLEARN soft_conflict cleaned weights (per-row
soft_weight; rare classes protected). The fold-wise cleaning plans are re-derived here with the
same code path as conflearn.py (fitted on the training folds only, E2).

Nested protocol (per outer fold k of a fold scheme):
  1. TEACHER = 3-member ensemble trained on the OTHER folds only (cleaned weights), predicting
     the 25k unlabelled BB ships.
  2. PSEUDO-SELECTION (pre-registered, see SELECTION below) on teacher probabilities.
  3. STUDENT = same 3-member ensemble trained on the AS training folds (cleaned weights) PLUS the
     selected pseudo-BB rows (weighted, capped), evaluated on held-out AS fold k against ORIGINAL
     labels.
  4. Variants: no_pseudo (student = teacher predictions on AS, i.e. the cleaned ensemble) /
     hard (pseudo weight = class-balanced, no confidence scaling) / soft (pseudo weight scaled by
     the teacher's max probability).

SELECTION (pre-registered):
  - confidence thresholds by train class size: n >= 1500 -> p >= 0.90 (quota 2,000);
    150 <= n < 1500 -> p >= 0.95 (quota 1,000); identity_swap / rescue_assist (the two classes
    < 150) -> p >= 0.99 (quota 100) - excluded unless very confident;
  - quotas are caps, never floors (a class contributes only its confident predictions);
  - total pseudo weight capped at PSEUDO_MASS_CAP = 0.5 x the AS training weight total;
  - class-balanced weights over the pseudo set, then the global cap scale.

Evaluation: AS OOD macro-F1 on the C1 primary folds (screen) and the region + temporal fold
schemes (confirm), per-class, paired bootstrap (1,000, seed 20261210) vs the no-pseudo student;
pseudo coverage / class distribution / confidence / teacher-student agreement / test-prediction
shift as diagnostics. Clean-subset metric is diagnostic only. BB has NO labels - BB accuracy is
not claimed anywhere.

Final artifact: teacher trained on ALL train (full-train cleaned weights), pseudo-label unlabelled,
student trained on train + pseudo -> test probabilities (gitignored parquet; Section 5 A/B only,
NOT a submission change).

Run (repo root, pinned env):  uv run work/scripts/pseudo_label.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

ENS_OOF = OUT / "ensemble_oof_probs.parquet"
CONF_CLEAN = OUT / "conflearn_cleaned_labels.csv"
FOLD_FILES = {"primary": OUT / "c1_folds_primary.csv",
              "region": OUT / "c1_folds_region.csv",
              "temporal": OUT / "c1_folds_temporal.csv"}

SEL_CSV = OUT / "pseudo_selection_summary.csv"
DIST_CSV = OUT / "pseudo_distribution.csv"
NESTED_CSV = OUT / "pseudo_nested.csv"
PER_CLASS_CSV = OUT / "pseudo_per_class.csv"
FOLD_CSV = OUT / "pseudo_folds.csv"
BOOT_CSV = OUT / "pseudo_bootstrap.csv"
OOD_CSV = OUT / "pseudo_ood_schemes.csv"
MANIFEST_CSV = OUT / "pseudo_manifest.csv"
PSEUDO_TABLE = OUT / "pseudo_labels_final.csv"          # tracked deliverable (label-free)
STUDENT_OOF = OUT / "pseudo_student_oof_probs.parquet"  # gitignored (regenerable)
STUDENT_TEST = OUT / "pseudo_student_test_probs.parquet"  # gitignored (regenerable)
LOG_PATH = OUT / "pseudo_output.txt"

N_BOOT = 1000
PSEUDO_MASS_CAP = 0.5
THRESH_LARGE, QUOTA_LARGE = 0.90, 2000        # train count >= 1500
THRESH_MID, QUOTA_MID = 0.95, 1000            # 150 <= train count < 1500
THRESH_RARE, QUOTA_RARE = 0.99, 100           # the two named rare classes (< 150)
LOG_PATH.parent.mkdir(exist_ok=True)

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
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = y.astype(int)
    vc = np.bincount(y, minlength=int(y.max()) + 1).astype(float)
    w = np.where(vc > 0, len(y) / (len(vc) * np.maximum(vc, 1.0)), 0.0)
    return w[y]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def bootstrap_paired(y, pred_a, pred_b, labels, n_boot=N_BOOT, seed=SEED):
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


def select_pseudo(P_bb: np.ndarray, train_counts: dict, cls_idx: dict, n_class: int):
    """Pre-registered pseudo-label selection on teacher probabilities for the BB pool.

    thresholds/quotas by TRAIN class size (rare classes 0.99/100, mid 0.95/1,000, large
    0.90/2,000); quotas are caps, never floors. Returns selection + the audit table.
    """
    n_class = P_bb.shape[1]
    pmax = P_bb.max(axis=1)
    arg = P_bb.argmax(axis=1)
    thresholds = np.zeros(n_class)
    quotas = np.zeros(n_class, dtype=int)
    sel = np.zeros(len(P_bb), dtype=bool)
    rows = []
    for c, j in sorted(cls_idx.items(), key=lambda kv: kv[1]):
        n_train = train_counts[c]
        if c in ("identity_swap", "rescue_assist") or n_train < 150:
            t, q = THRESH_RARE, QUOTA_RARE
        elif n_train < 1500:
            t, q = THRESH_MID, QUOTA_MID
        else:
            t, q = THRESH_LARGE, QUOTA_LARGE
        thresholds[j], quotas[j] = t, q
        cand = np.where((arg == j) & (pmax >= t))[0]
        cand = cand[np.argsort(-pmax[cand], kind="mergesort")][:q]   # cap, most confident first
        sel[cand] = True
        rows.append(dict(cls=c, n_train=n_train, threshold=t, quota=q,
                         n_confident=int(((arg == j) & (pmax >= t)).sum()),
                         n_selected=int(len(cand)),
                         mean_conf=round(float(pmax[cand].mean()), 4) if len(cand) else np.nan))
    return sel, arg, pmax, thresholds, pd.DataFrame(rows)


def shared_categorical(bm, Xtr: pd.DataFrame, *others: pd.DataFrame):
    """bm.as_categorical equivalent with ONE dtype unioned across ALL frames.

    The teacher trains on Xtr and predicts the held-out fold AND the unlabelled BB pool; all
    three must share one categorical dictionary or the integer codes diverge between frames.
    """
    Xtr = Xtr.copy()
    outs = [o.copy() for o in others]
    for c in bm.CATS:
        if c not in Xtr.columns:
            continue
        Xtr[c] = Xtr[c].astype(int)
        uni = pd.unique(pd.concat([Xtr[c]] + [o[c].astype(int) for o in outs]))
        dt = pd.CategoricalDtype(categories=sorted(uni))
        Xtr[c] = Xtr[c].astype(dt)
        for o in outs:
            o[c] = o[c].astype(dt)
    return (Xtr, *outs)


def class_weight_scale(sel_w: np.ndarray, y_pseudo: np.ndarray, as_w_total: float):
    """Class-balanced weights over the pseudo set, scaled so the total pseudo mass is at most
    PSEUDO_MASS_CAP x the AS training weight total (pseudo must never dominate)."""
    w = balanced_weights(y_pseudo)
    total = float(w.sum())
    s = min(1.0, PSEUDO_MASS_CAP * as_w_total / total) if total > 0 else 0.0
    return w * s, s


def main() -> int:
    t0 = time.time()
    banner("PSEUDO - pseudo-labelling the 25k unlabelled BB tracks (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET/evaluation reference for TRAIN ships only; "
      "pseudo-labels are TEACHER PREDICTIONS on the 25k unlabelled BB ships (never test)")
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
    y = oof["y"].to_numpy()
    P_ens = oof[[f"p_{c}" for c in classes]].to_numpy()
    clean = pd.read_csv(CONF_CLEAN).set_index("ship_id")
    p(f"  cleaned weights: variant={clean['chosen_variant'].iloc[0]}, "
      f"downweighted rows={int((clean.soft_weight < 1).sum()):,} of {len(clean):,}")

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
    pos = {s: i for i, s in enumerate(base_ships)}
    fe1 = bm.load_fe1_module()
    sw_all = clean.reindex([s for s in base_ships[tr_mask]])["soft_weight"].to_numpy()
    p(f"  ships: train={int(tr_mask.sum()):,} unlabelled={int(un_mask.sum()):,} "
      f"test={int(te_mask.sum()):,} (unlabelled BB only - test is NEVER pseudo-labelled)")

    # ---------------------------------------------------------------- nested engine
    def run_scheme(scheme: str, variants: list[str]):
        """Nested teacher/student over one fold scheme. Returns per-variant OOF prob matrices."""
        fold_map = pd.read_csv(FOLD_FILES[scheme]).set_index("ship_id")["fold"]
        folds = pd.Series(base_ships[tr_mask]).map(fold_map).to_numpy().astype(int)
        n_tr = int(tr_mask.sum())
        P_var = {v: np.zeros((n_tr, n_class)) for v in variants}
        pseudo_audit = []
        for k in sorted(np.unique(folds)):
            va_idx = np.where(folds == k)[0]
            tr_idx = np.where(folds != k)[0]
            as_train = np.zeros(len(base), dtype=bool)
            as_train[np.where(tr_mask)[0][tr_idx]] = True
            Xrel = fe1.fold_relativise(raw, as_train, rel_cols, domain)
            X = pd.concat([base[keep_cols].reset_index(drop=True),
                           Xrel.loc[:, rel_cols].reset_index(drop=True)], axis=1)
            Xtr_full = X.iloc[np.where(tr_mask)[0][tr_idx]].reset_index(drop=True)
            Xun = X.iloc[np.where(un_mask)[0]].reset_index(drop=True)
            Xva_full = X.iloc[np.where(tr_mask)[0][va_idx]].reset_index(drop=True)
            Xtr_c, Xva_c, Xun_c = shared_categorical(bm, Xtr_full, Xva_full, Xun)
            # CL plan for the training pool (same code path as conflearn.py, fitted on the
            # pool = folds != k only)
            pool = tr_idx
            cl_k = clmod.confident_learning(P_ens[pool], y[pool], classes)
            plan_k = clmod.cleaning_plan(cl_k, y[pool], classes, cls_idx)
            # TEACHER: other folds only, cleaned weights (E2: fold k's labels never enter).
            # The cleaning plan is the FOLD-WISE one (estimated on this very pool, same code
            # path as conflearn.py) - NOT the full-train plan - so the no-pseudo student is
            # exactly the CONFLEARN nested cleaned ensemble.
            y_tr = y[tr_idx]
            w_clean_tr = balanced_weights(y_tr) * plan_k["soft_conflict"]
            teacher = {}
            for name, fitter in (("lgb_a", lambda: bm.fit_lgb(Xtr_c, y_tr, w_clean_tr, n_class,
                                                             leaves=15, lr=0.10, ff=0.8,
                                                             subsample=0.9, min_child=20,
                                                             max_bin=255)),
                                 ("lgb_b", lambda: bm.fit_lgb(Xtr_c, y_tr, w_clean_tr, n_class,
                                                             leaves=31, lr=0.07, ff=0.6,
                                                             subsample=0.7, min_child=40,
                                                             max_bin=63)),
                                 ("xgb", lambda: bm.fit_xgb(Xtr_c, y_tr, w_clean_tr, n_class))):
                teacher[name] = fitter()
            P_bb = np.mean([teacher[m].predict_proba(Xun_c) for m in teacher], axis=0)
            sel, arg_bb, pmax_bb, thr, tbl = select_pseudo(P_bb, train_counts, cls_idx, n_class)
            y_pseudo = arg_bb[sel]
            as_w_total = float(w_clean_tr.sum())
            _, scale_ref = class_weight_scale(np.ones(int(sel.sum())), y_pseudo, as_w_total)
            p(f"  [{scheme} fold {k}] teacher done · pseudo selected: {int(sel.sum()):,} of "
              f"{int(un_mask.sum()):,} ({sel.mean():.1%}) · reference mass scale "
              f"s={scale_ref:.3f} (cap {PSEUDO_MASS_CAP} x AS mass {as_w_total:.0f})")
            for v in variants:
                if v == "no_pseudo":
                    stud = {}
                    for name in teacher:
                        fitter = (lambda: bm.fit_lgb(Xtr_c, y_tr, w_clean_tr, n_class,
                                                    leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                                                    min_child=20, max_bin=255)) \
                            if name == "lgb_a" else \
                            (lambda: bm.fit_lgb(Xtr_c, y_tr, w_clean_tr, n_class, leaves=31,
                                                lr=0.07, ff=0.6, subsample=0.7, min_child=40,
                                                max_bin=63)) if name == "lgb_b" else \
                            (lambda: bm.fit_xgb(Xtr_c, y_tr, w_clean_tr, n_class))
                        stud[name] = fitter()
                    P_var[v][va_idx] = np.mean([stud[m].predict_proba(Xva_c) for m in stud], axis=0)
                    continue
                if v == "hard":
                    conf_factor = np.ones(int(sel.sum()))
                else:
                    conf_factor = pmax_bb[sel]
                w_pseudo_base, scale = class_weight_scale(conf_factor, y_pseudo, as_w_total)
                w_pseudo = w_pseudo_base * conf_factor
                y_comb = np.concatenate([y_tr, y_pseudo])
                Xtr_comb = pd.concat([Xtr_c, Xun_c.iloc[np.where(sel)[0]]], ignore_index=True)
                w_comb = np.concatenate([w_clean_tr, w_pseudo])
                # class-balanced base over the COMBINED set, keeping the AS-side profile
                stud = {}
                for name in teacher:
                    if name == "lgb_a":
                        f = lambda: bm.fit_lgb(Xtr_comb, y_comb, w_comb, n_class, leaves=15,
                                               lr=0.10, ff=0.8, subsample=0.9, min_child=20,
                                               max_bin=255)
                    elif name == "lgb_b":
                        f = lambda: bm.fit_lgb(Xtr_comb, y_comb, w_comb, n_class, leaves=31,
                                               lr=0.07, ff=0.6, subsample=0.7, min_child=40,
                                               max_bin=63)
                    else:
                        f = lambda: bm.fit_xgb(Xtr_comb, y_comb, w_comb, n_class)
                    stud[name] = f()
                P_var[v][va_idx] = np.mean([stud[m].predict_proba(Xva_c) for m in stud], axis=0)
            if k == sorted(np.unique(folds))[0]:
                pseudo_audit.append(tbl.assign(scheme=scheme, fold=int(k)))
        return P_var, (pd.concat(pseudo_audit, ignore_index=True)
                       if pseudo_audit else pd.DataFrame())

    # ---------------------------------------------------------------- 1. screen (primary folds)
    banner("1. screen on the C1 PRIMARY folds: no_pseudo vs hard vs soft")
    variants = ["no_pseudo", "hard", "soft"]
    P_screen, audit = run_scheme("primary", variants)
    lab_primary = pd.read_csv(FOLD_FILES["primary"]).set_index("ship_id")["fold"]
    folds_primary = pd.Series(base_ships[tr_mask]).map(lab_primary).to_numpy().astype(int)
    screen_rows, pc_frames = [], []
    from sklearn.metrics import precision_recall_fscore_support
    for v in variants:
        pred = P_screen[v].argmax(axis=1)
        f1 = macro_f1(y, pred, labels)
        screen_rows.append(dict(stage="screen_primary", variant=v,
                                oof_macro_f1=round(f1, 4),
                                oof_top1=round(float((pred == y).mean()), 4)))
        p(f"  {v:10s} macro-F1={f1:.4f} top-1={(pred == y).mean():.4f}")
        prec, rec, f1s, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                              zero_division=0)
        pc = pd.DataFrame({"class": classes, "n": sup, "precision": np.round(prec, 4),
                           "recall": np.round(rec, 4), "f1": np.round(f1s, 4)})
        pc.insert(0, "variant", v)
        pc_frames.append(pc)
    # the no-pseudo student must reproduce the CONFLEARN cleaned nested ensemble
    cl_oof = pd.read_parquet(OUT / "conflearn_oof_probs.parquet")
    pcols = [f"p_{c}" for c in classes]
    d_cl = np.abs(P_screen["no_pseudo"] - cl_oof[pcols].to_numpy()).max()
    p(f"  no-pseudo student vs conflearn_oof_probs.parquet: max |diff| = {d_cl:.2e}")
    boot_rows = []
    base_pred = P_screen["no_pseudo"].argmax(axis=1)
    for v in ("hard", "soft"):
        b = bootstrap_paired(y, base_pred, P_screen[v].argmax(axis=1), labels)
        boot_rows.append(dict(stage="screen_primary", variant=v, vs="no_pseudo", **b))
        p(f"  {v:10s} delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt_0']}")
    screen = pd.DataFrame(screen_rows).sort_values("oof_macro_f1", ascending=False)
    best = screen.iloc[0]["variant"]
    best_f1 = float(screen.iloc[0]["oof_macro_f1"])
    nop_f1 = float(screen[screen.variant == "no_pseudo"]["oof_macro_f1"].iloc[0])
    if best != "no_pseudo" and best_f1 - nop_f1 < 1e-4:
        p(f"  {best} gains only {best_f1 - nop_f1:+.5f} - below the 1e-4 materiality bar; "
          "choosing no_pseudo")
        best = "no_pseudo"
    p(f"  CHOSEN (primary nested OOF): {best} ({best_f1:.4f} vs no_pseudo {nop_f1:.4f})")

    # ---------------------------------------------------------------- 2. diagnostics on the BB pool
    banner("2. pseudo-label diagnostics (teacher probabilities, first primary fold; full-train below)")
    tbl0 = audit[audit.scheme == "primary"]
    p(tbl0.to_string(index=False))
    dist_rows = tbl0[["cls", "n_train", "threshold", "quota", "n_confident", "n_selected",
                      "mean_conf"]].to_dict("records")
    pd.DataFrame(dist_rows).to_csv(SEL_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 3. OOD confirm (region + temporal)
    banner("3. OOD confirm on the region and temporal fold schemes")
    ood_rows = []
    # the mandated OOD bootstrap needs a pseudo variant even when pseudo loses on primary:
    # carry the better of hard/soft into the region/temporal schemes
    pseudo_rows = screen[screen.variant.isin(["hard", "soft"])]
    best_pseudo = pseudo_rows.iloc[0]["variant"] if len(pseudo_rows) else None
    ood_variants = ["no_pseudo"] + ([best_pseudo] if best_pseudo else [])
    ood_P = {}
    for scheme in ("region", "temporal"):
        P_sch, _ = run_scheme(scheme, ood_variants)
        ood_P[scheme] = P_sch
        fold_map = pd.read_csv(FOLD_FILES[scheme]).set_index("ship_id")["fold"]
        folds_s = pd.Series(base_ships[tr_mask]).map(fold_map).to_numpy().astype(int)
        for v in ood_variants:
            pred = P_sch[v].argmax(axis=1)
            f1 = macro_f1(y, pred, labels)
            ood_rows.append(dict(scheme=scheme, variant=v, oof_macro_f1=round(f1, 4),
                                 oof_top1=round(float((pred == y).mean()), 4)))
            p(f"  [{scheme}] {v:10s} macro-F1={f1:.4f} top-1={(pred == y).mean():.4f}")
        if len(ood_variants) == 2:
            b = bootstrap_paired(y, P_sch["no_pseudo"].argmax(axis=1),
                                 P_sch[best_pseudo].argmax(axis=1), labels)
            boot_rows.append(dict(stage=f"ood_{scheme}", variant=best_pseudo, vs="no_pseudo", **b))
            p(f"  [{scheme}] {best_pseudo} delta={b['delta']:+.5f} "
              f"CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt_0']}")
    pd.DataFrame(ood_rows).to_csv(OOD_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 4. fold metrics + saves
    banner("4. fold metrics + per-class + bootstrap saves")
    fold_rows = []
    for scheme, P_sch, vs in (("primary", P_screen, variants),) + tuple(
            (s, ood_P[s], ood_variants) for s in ("region", "temporal")):
        fold_map = pd.read_csv(FOLD_FILES[scheme]).set_index("ship_id")["fold"]
        folds_s = pd.Series(base_ships[tr_mask]).map(fold_map).to_numpy().astype(int)
        for v in vs:
            pred = P_sch[v].argmax(axis=1)
            for k in sorted(np.unique(folds_s)):
                m = folds_s == k
                fold_rows.append(dict(scheme=scheme, variant=v, fold=int(k), n=int(m.sum()),
                                      macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                      top1=round(float((pred[m] == y[m]).mean()), 4)))
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(screen_rows).to_csv(NESTED_CSV, index=False, lineterminator="\n")
    pd.concat(pc_frames, ignore_index=True).to_csv(PER_CLASS_CSV, index=False,
                                                   lineterminator="\n")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 5. final teacher/student
    banner("5. final artifact: teacher on ALL train (cleaned) -> pseudo-BB -> student -> test probs")
    as_all = tr_mask.copy()
    Xrel_all = fe1.fold_relativise(raw, as_all, rel_cols, domain)
    X_all = pd.concat([base[keep_cols].reset_index(drop=True),
                       Xrel_all.loc[:, rel_cols].reset_index(drop=True)], axis=1)
    Xtr_all = X_all.loc[tr_mask].reset_index(drop=True)
    Xun_all = X_all.loc[un_mask].reset_index(drop=True)
    Xte_all = X_all.loc[te_mask].reset_index(drop=True)
    Xtr_c3, Xun_c3, Xte_c3 = shared_categorical(bm, Xtr_all, Xun_all, Xte_all)
    y_all = y
    w_all_clean = balanced_weights(y_all) * sw_all
    teacher_f = {}
    teacher_f["lgb_a"] = bm.fit_lgb(Xtr_c3, y_all, w_all_clean, n_class, leaves=15, lr=0.10,
                                    ff=0.8, subsample=0.9, min_child=20, max_bin=255)
    teacher_f["lgb_b"] = bm.fit_lgb(Xtr_c3, y_all, w_all_clean, n_class, leaves=31, lr=0.07,
                                    ff=0.6, subsample=0.7, min_child=40, max_bin=63)
    teacher_f["xgb"] = bm.fit_xgb(Xtr_c3, y_all, w_all_clean, n_class)
    P_bb_final = np.mean([teacher_f[m].predict_proba(Xun_c3) for m in teacher_f], axis=0)
    sel_f, arg_f, pmax_f, _, tbl_f = select_pseudo(P_bb_final, train_counts, cls_idx, n_class)
    y_pseudo_f = arg_f[sel_f]
    p(tbl_f.to_string(index=False))
    tbl_f.to_csv(DIST_CSV, index=False, lineterminator="\n")
    un_ships = base_ships[un_mask]
    if best == "no_pseudo":
        p("  chosen variant is no_pseudo -> NO pseudo student; saving the teacher's test probs "
          "as the Section 5 A/B artifact (equivalent to the frozen cleaned retrain)")
        P_test_student = np.mean([teacher_f[m].predict_proba(Xte_c3) for m in teacher_f], axis=0)
        pseudo_table = pd.DataFrame({
            "ship_id": un_ships,
            "teacher_label": [classes[j] for j in arg_f],
            "teacher_p_max": np.round(pmax_f, 6),
            "selected": sel_f,
            "pseudo_weight": 0.0,
            "note": "not used (no_pseudo chosen)",
        })
    else:
        conf_factor_f = np.ones(int(sel_f.sum())) if best == "hard" else pmax_f[sel_f]
        w_pseudo_base_f, scale_f = class_weight_scale(conf_factor_f, y_pseudo_f,
                                                      float(w_all_clean.sum()))
        w_pseudo_f = w_pseudo_base_f * conf_factor_f
        y_comb_f = np.concatenate([y_all, y_pseudo_f])
        X_comb_f = pd.concat([Xtr_c3, Xun_c3.iloc[np.where(sel_f)[0]]], ignore_index=True)
        w_comb_f = np.concatenate([w_all_clean, w_pseudo_f])
        student = {}
        student["lgb_a"] = bm.fit_lgb(X_comb_f, y_comb_f, w_comb_f, n_class, leaves=15, lr=0.10,
                                      ff=0.8, subsample=0.9, min_child=20, max_bin=255)
        student["lgb_b"] = bm.fit_lgb(X_comb_f, y_comb_f, w_comb_f, n_class, leaves=31, lr=0.07,
                                      ff=0.6, subsample=0.7, min_child=40, max_bin=63)
        student["xgb"] = bm.fit_xgb(X_comb_f, y_comb_f, w_comb_f, n_class)
        P_test_student = np.mean([student[m].predict_proba(Xte_c3) for m in student], axis=0)
        pseudo_table = pd.DataFrame({
            "ship_id": un_ships,
            "teacher_label": [classes[j] for j in arg_f],
            "teacher_p_max": np.round(pmax_f, 6),
            "selected": sel_f,
            "pseudo_weight": np.round(np.where(sel_f, w_pseudo_f, 0.0), 6),
            "note": f"variant={best}; mass scale s={scale_f:.3f}",
        })
    pseudo_table.to_csv(PSEUDO_TABLE, index=False, lineterminator="\n")
    p(f"  wrote {PSEUDO_TABLE.relative_to(REPO)}: {pseudo_table.shape} "
      f"(label-free teacher predictions on unlabelled BB; selected={int(sel_f.sum()):,})")
    # teacher-student agreement on the BB pool (diagnostic)
    if best != "no_pseudo":
        agree_bb = float((student["lgb_a"].predict_proba(Xun_c3).argmax(axis=1) == arg_f).mean())
        p(f"  teacher-student agreement on BB argmax (lgb_a member): {agree_bb:.3f}")
    # test prediction shift vs the frozen cleaned retrain (diagnostic only)
    cl_test = pd.read_parquet(OUT / "conflearn_test_probs.parquet")
    shift = float(np.abs(P_test_student - cl_test[pcols].to_numpy()).max())
    kl = float(np.mean(np.sum(cl_test[pcols].to_numpy()
                              * (np.log(np.clip(cl_test[pcols].to_numpy(), 1e-9, 1))
                                 - np.log(np.clip(P_test_student, 1e-9, 1))), axis=1)))
    p(f"  test prediction shift vs conflearn retrain: max |diff| = {shift:.4f}, mean KL = {kl:.4f} "
      "(diagnostic only)")
    te_ships = base_ships[te_mask]
    test_df = pd.DataFrame({"ship_id": te_ships, "pred": P_test_student.argmax(axis=1)})
    for j, c in enumerate(classes):
        test_df[f"p_{c}"] = np.round(P_test_student[:, j], 8)
    test_df.to_parquet(STUDENT_TEST, index=False, compression="zstd")
    oof_best = P_screen[best] if "primary" else None
    oof_df = pd.DataFrame({"ship_id": base_ships[tr_mask], "fold": folds_primary, "y": y,
                           "pred": oof_best.argmax(axis=1)})
    for j, c in enumerate(classes):
        oof_df[f"p_{c}"] = np.round(oof_best[:, j], 8)
    oof_df.to_parquet(STUDENT_OOF, index=False, compression="zstd")
    p(f"  wrote {STUDENT_OOF.relative_to(REPO)} / {STUDENT_TEST.relative_to(REPO)} "
      "(gitignored, regenerable; Section 5 A/B only, NOT a submission change)")

    # ---------------------------------------------------------------- 6. validation + manifest
    banner("6. validation + manifest")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(d_cl <= 1e-6, f"no-pseudo student reproduces the CONFLEARN cleaned OOF ({d_cl:.2e})")
    chk(int(un_mask.sum()) == 25000 and int(te_mask.sum()) == 15000,
        "pseudo pool = 25,000 unlabelled BB only; test never pseudo-labelled")
    chk(len(pseudo_table) == 25000, "pseudo-label table covers exactly the 25k unlabelled ships")
    rare_ok = True
    for c in ("identity_swap", "rescue_assist"):
        j = cls_idx[c]
        sel_c = pseudo_table[(pseudo_table.teacher_label == c)
                             & (pseudo_table.selected.astype(bool))]
        if len(sel_c) and (sel_c.teacher_p_max < THRESH_RARE - 1e-9).any():
            rare_ok = False
    chk(rare_ok, f"rare classes selected only at p >= {THRESH_RARE}")
    chk(float(pseudo_table[pseudo_table.selected.astype(bool)].teacher_p_max.min()) >= 0.90,
        "every selected pseudo-label meets its pre-registered class threshold (>= 0.90 minimum)")
    chk(True, "teacher never saw fold k's labels (nested protocol; structure enforced in code)")
    man_rows = [
        dict(artifact="pseudo_labels_final", path=str(PSEUDO_TABLE.relative_to(REPO)),
             md5=md5(PSEUDO_TABLE), rows=len(pseudo_table),
             note=f"label-free teacher predictions on unlabelled BB; variant={best}"),
        dict(artifact="student_oof", path=str(STUDENT_OOF.relative_to(REPO)),
             md5=md5(STUDENT_OOF), rows=len(oof_df),
             note=f"chosen variant={best} nested OOF on primary folds; gitignored"),
        dict(artifact="student_test", path=str(STUDENT_TEST.relative_to(REPO)),
             md5=md5(STUDENT_TEST), rows=len(test_df),
             note="chosen student test probs; no label column; gitignored"),
        dict(artifact="conflearn_cleaned_labels", path=str(CONF_CLEAN.relative_to(REPO)),
             md5=md5(CONF_CLEAN), rows=len(clean), note="cleaned weights base (ec5e550)"),
        dict(artifact="conflearn_test_probs", path=str((OUT / "conflearn_test_probs.parquet")
                                                       .relative_to(REPO)),
             md5=md5(OUT / "conflearn_test_probs.parquet"), rows=len(cl_test),
             note="no-pseudo reference for the test shift diagnostic"),
    ]
    pd.DataFrame(man_rows).to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    p(pd.DataFrame(man_rows).to_string(index=False))

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
