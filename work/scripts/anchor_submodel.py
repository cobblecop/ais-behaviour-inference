#!/usr/bin/env python
"""ANCHOR — targeted at_anchor / loiter / drift / fuel submodel (nested C1 evaluation).

LABEL DISCIPLINE (W-ANCHOR-1): train_labels.csv is read ONLY as the supervised target and the
evaluation reference for TRAIN ships. No label-derived feature is created. Group 6 (FE2) columns
are LABEL-FREE and used per-fold; no Group 8 / DROP column enters any matrix. No test labels, no
sample_submission labels, no leaderboard, no external data, no token. No data file is modified;
outputs/submission.csv is NEVER touched.

Design:
  Candidate set = TRAIN ships whose base ensemble-add argmax is `at_anchor`.
  Specialist = 4-class LGBM (at_anchor, rendezvous_wait, drifting_breakdown, fuel_transfer) on
  FE1 (53 KEEP + 55 REL) + Group 6 (33 KEEP + 7 REL), balanced weights * CONFLEARN soft_weight.
  Correction = blend alpha * specialist (expanded to 18 classes) + (1-alpha) * base for candidate
  ships only. alpha is tuned on the OTHER C1 folds (inner leave-one-fold-out) and applied to the
  held-out fold -> nested OOF corrected predictions. Adopt only if the nested OOF improves with a
  paired-bootstrap CI excluding 0; if adopted, write outputs/submission_anchor.csv (base test
  probs + correction), never overwriting outputs/submission.csv.

Run (repo root, pinned env): uv run work/scripts/anchor_submodel.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_BOOT = 1000

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"
G6_PARQUET = FEAT / "fe2_encounter.parquet"
G6_MANIFEST = FEAT / "fe2_manifest.csv"
FOLDS_CSV = OUT / "c1_folds_primary.csv"
CLEAN = OUT / "conflearn_cleaned_labels.csv"

METRICS_CSV = OUT / "anchor_metrics.csv"
CLASS_CSV = OUT / "anchor_target_class.csv"
CONF_CSV = OUT / "anchor_confusion.csv"
BOOT_CSV = OUT / "anchor_bootstrap.csv"
ALPHA_CSV = OUT / "anchor_alphas.csv"
SUB_ANCHOR = REPO / "outputs" / "submission_anchor.csv"
LOG_PATH = OUT / "anchor_output.txt"

TARGETS = ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer"]
ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)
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


def main() -> int:
    banner("ANCHOR — targeted at_anchor submodel (SEED=20261210)")
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    g6mod = load_module("g6_ablation", REPO / "work" / "scripts" / "g6_ablation.py")
    confusion_paired = load_module("conflearn", REPO / "work" / "scripts" / "conflearn.py")
    fe1 = bm.load_fe1_module()

    for f in (BASE_OOF, BASE_TEST, FE1_BASE, FE1_RAW, G6_PARQUET, CLEAN, FOLDS_CSV):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    man1 = pd.read_csv(FE1_MANIFEST)
    keep1 = man1.loc[man1.decision == "KEEP", "feature"].tolist()
    rel1 = man1.loc[man1.decision == "RELATIVISE", "feature"].tolist()
    man6 = pd.read_csv(G6_MANIFEST)
    keep6 = man6.loc[man6.decision == "KEEP", "feature"].tolist()
    rel6 = man6.loc[man6.decision == "RELATIVISE", "feature"].tolist()
    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    g6 = (pd.read_parquet(G6_PARQUET).set_index("ship_id").reindex(base["ship_id"])
          .reset_index())
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    ships_all = base["ship_id"].to_numpy()
    tr_pos = np.where(tr_mask)[0]
    te_pos = np.where(~tr_mask)[0]

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    n_class = len(classes)
    labels = list(range(n_class))
    ships_tr = ships_all[tr_pos]
    y = lab.set_index("ship_id")["label"].map(cls_idx).reindex(ships_tr).to_numpy().astype(int)
    folds = (pd.read_csv(FOLDS_CSV).set_index("ship_id").loc[ships_tr, "fold"]
             .to_numpy().astype(int))
    fold_ids = sorted(np.unique(folds).tolist())
    clean = pd.read_csv(CLEAN).set_index("ship_id").loc[ships_tr]
    soft = clean["soft_weight"].to_numpy().astype(float)

    oof = pd.read_parquet(BASE_OOF).set_index("ship_id").loc[ships_tr]
    assert (oof["y"].to_numpy() == y).all() and (oof["fold"].to_numpy() == folds).all()
    P = oof[[f"p_{c}" for c in classes]].to_numpy()
    base_pred = P.argmax(1)
    assert abs(f1_score(y, base_pred, labels=labels, average="macro", zero_division=0)
               - 0.3791) < 5e-4, "base OOF must reproduce 0.3791"

    j_anchor = cls_idx["at_anchor"]
    tgt = [cls_idx[c] for c in TARGETS]
    tgt_local = {c: i for i, c in enumerate(tgt)}
    cand_tr = base_pred == j_anchor
    p(f"train candidates (base argmax == at_anchor): {int(cand_tr.sum())} of {len(y)}")
    p("candidate true labels: " + ", ".join(
        f"{c}={int((y[cand_tr] == cls_idx[c]).sum())}" for c in TARGETS)
      + ", other=" + str(int((~np.isin(y[cand_tr], tgt)).sum())))

    # ---- feature assembly (FE1 KEEP+REL + G6 KEEP+REL), one matrix per relativisation mask
    def build(as_train):
        xr1 = fe1.fold_relativise(raw, as_train, rel1, domain)
        xa = pd.concat([base[keep1].reset_index(drop=True),
                        xr1.loc[:, rel1].reset_index(drop=True)], axis=1)
        xr6 = g6mod.g6_relativise(g6, as_train, rel6, domain)
        X = pd.concat([xa, g6[keep6].reset_index(drop=True),
                       xr6.reset_index(drop=True)], axis=1)
        forbidden = [c for c in X.columns
                     if c in set(man1.loc[man1.decision == "DROP", "feature"])
                     or c in set(man6.loc[man6.decision == "DROP", "feature"])]
        assert not forbidden, f"DROP features reached the matrix: {forbidden}"
        assert not any(c.startswith("g8") or "group8" in c.lower() for c in X.columns)
        return X

    def fit_specialist(Xrows, row_sel):
        """4-class LGBM on the selected candidate TRAIN rows (global row ids in tr_pos)."""
        rr = tr_pos[row_sel]
        # local 4-class labels; candidate rows outside TARGETS are given the leave-one-out
        # 'other' handling by dropping them from the specialist target (they stay at_anchor).
        yl = np.array([tgt_local.get(v, -1) for v in y[row_sel]])
        keep = yl >= 0
        Xtr, _ = bm.as_categorical(Xrows.iloc[rr[keep]].reset_index(drop=True),
                                   Xrows.iloc[rr[keep]].reset_index(drop=True))
        w = bm.balanced_weights(yl[keep]) * soft[row_sel][keep]
        return bm.fit_lgb(Xtr, yl[keep], w, 4, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                          min_child=20, max_bin=255), keep

    def spec_probs_18(clf, Xrows, rr):
        Xq, _ = bm.as_categorical(Xrows.iloc[rr].reset_index(drop=True),
                                  Xrows.iloc[rr].reset_index(drop=True))
        pr = clf.predict_proba(Xq)  # columns follow clf.classes_ order
        out = np.zeros((len(rr), n_class))
        for col, lc in enumerate(clf.classes_):
            out[:, tgt[int(lc)]] = pr[:, col]
        return out

    # ---------------------------------------------------------------- nested outer loop
    banner("1. nested outer folds: specialist + alpha tuning (inner leave-one-fold-out)")
    corrected_pred = np.zeros(len(y), dtype=int)
    alpha_rows = []
    for k in fold_ids:
        as_train = np.zeros(len(base), dtype=bool)
        as_train[tr_pos[folds != k]] = True
        Xf = build(as_train)
        pool = np.where(folds != k)[0]
        va = np.where(folds == k)[0]
        # inner leave-one-fold-out on the pool -> alpha
        Sinner = {}
        for j in [x for x in fold_ids if x != k]:
            sel_tr = pool[cand_tr[pool] & (folds[pool] != j)]
            Sel_va = pool[cand_tr[pool] & (folds[pool] == j)]
            clf_j, _ = fit_specialist(Xf, sel_tr)
            Sinner[j] = spec_probs_18(clf_j, Xf, tr_pos[Sel_va])
        best_a, best_s = 0.0, -1.0
        for a in ALPHA_GRID:
            # assemble inner-OOF corrected matrix for the pool
            Pc = P.copy()
            for j, S in Sinner.items():
                vj = np.where(folds == j)[0]
                vc = vj[cand_tr[vj]]
                Pc[vc] = (1.0 - a) * P[vc] + a * S
            s = f1_score(y[pool], Pc[pool].argmax(1), labels=labels, average="macro",
                         zero_division=0)
            if s > best_s:
                best_s, best_a = s, float(a)
        # final specialist on the full pool
        sel_tr = pool[cand_tr[pool]]
        clf_k, _ = fit_specialist(Xf, sel_tr)
        Sel_va = va[cand_tr[va]]
        Sva = spec_probs_18(clf_k, Xf, tr_pos[Sel_va])
        Pc_va = P.copy()
        if len(Sel_va):
            Pc_va[va] = P[va].copy()
            Pc_va[Sel_va] = (1.0 - best_a) * P[Sel_va] + best_a * Sva
        corrected_pred[va] = Pc_va[va].argmax(1)
        alpha_rows.append(dict(fold=int(k), n_cand=int(cand_tr[va].sum()),
                               alpha=best_a, pool_tuned_macro_f1=round(best_s, 4),
                               fold_base=round(f1_score(y[va], base_pred[va], labels=labels,
                                                        average="macro", zero_division=0), 4),
                               fold_corrected=round(f1_score(y[va], corrected_pred[va],
                                                             labels=labels, average="macro",
                                                             zero_division=0), 4)))
        p(f"  fold {k}: candidates={int(cand_tr[va].sum())} alpha={best_a} "
          f"base={alpha_rows[-1]['fold_base']} corrected={alpha_rows[-1]['fold_corrected']}")

    base_f1 = float(f1_score(y, base_pred, labels=labels, average="macro", zero_division=0))
    corr_f1 = float(f1_score(y, corrected_pred, labels=labels, average="macro",
                             zero_division=0))
    p(f"nested OOF macro-F1: base={base_f1:.4f} corrected={corr_f1:.4f} "
      f"(delta {corr_f1 - base_f1:+.4f})")

    boot = confusion_paired.bootstrap_paired(y, base_pred, corrected_pred, labels,
                                             n_boot=N_BOOT, seed=SEED)
    p(f"paired bootstrap vs base: delta={boot['delta']:+.5f} "
      f"CI=[{boot['lo']:+.5f},{boot['hi']:+.5f}] p>0={boot['p_gt_0']}")

    prec_b, rec_b, f1_b, sup = precision_recall_fscore_support(y, base_pred, labels=tgt,
                                                               zero_division=0)
    prec_c, rec_c, f1_c, _ = precision_recall_fscore_support(y, corrected_pred, labels=tgt,
                                                             zero_division=0)
    cls_rows = [dict(cls=TARGETS[i], n=int(sup[i]),
                     base_f1=round(f1_b[i], 4), corrected_f1=round(f1_c[i], 4),
                     base_precision=round(prec_b[i], 4), corrected_precision=round(prec_c[i], 4),
                     base_recall=round(rec_b[i], 4), corrected_recall=round(rec_c[i], 4))
                for i in range(len(TARGETS))]
    cm_b = confusion_matrix(y, base_pred, labels=tgt)
    cm_c = confusion_matrix(y, corrected_pred, labels=tgt)
    conf_rows = ([dict(kind="base", true=TARGETS[i], **{TARGETS[j]: int(cm_b[i, j])
                                                        for j in range(len(tgt))})
                  for i in range(len(tgt))]
                 + [dict(kind="corrected", true=TARGETS[i],
                         **{TARGETS[j]: int(cm_c[i, j]) for j in range(len(tgt))})
                    for i in range(len(tgt))])

    adopted = bool(corr_f1 > base_f1 and boot["lo"] > 0)
    metrics = pd.DataFrame([
        dict(model="base_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="anchor_corrected_nested", oof_macro_f1=round(corr_f1, 4)),
        dict(model="delta", oof_macro_f1=round(corr_f1 - base_f1, 5)),
        dict(model="section5_tuned_reference", oof_macro_f1=0.3844),
    ])
    metrics.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(cls_rows).to_csv(CLASS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(conf_rows).to_csv(CONF_CSV, index=False, lineterminator="\n")
    pd.DataFrame([boot]).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(alpha_rows).to_csv(ALPHA_CSV, index=False, lineterminator="\n")
    p(f"adopted={adopted} (nested improved AND bootstrap CI excludes 0)")

    # ---------------------------------------------------------------- test submission
    if adopted:
        banner("2. adopted -> writing outputs/submission_anchor.csv (submission.csv untouched)")
        as_all = tr_mask.copy()
        Xall = build(as_all)
        sel_all = np.where(cand_tr)[0]
        clf_all, _ = fit_specialist(Xall, sel_all)
        te = pd.read_parquet(BASE_TEST)
        Pt = te[[f"p_{c}" for c in classes]].to_numpy()
        base_pred_te = Pt.argmax(1)
        cand_te = base_pred_te == j_anchor
        a_med = float(np.median([r["alpha"] for r in alpha_rows]))
        S_te = np.zeros((int(cand_te.sum()), n_class))
        if int(cand_te.sum()):
            Xq, _ = bm.as_categorical(Xall.iloc[te_pos[cand_te]].reset_index(drop=True),
                                      Xall.iloc[te_pos[cand_te]].reset_index(drop=True))
            pr = clf_all.predict_proba(Xq)
            for col, lc in enumerate(clf_all.classes_):
                S_te[:, tgt[int(lc)]] = pr[:, col]
        Pte = Pt.copy()
        idx = np.where(cand_te)[0]
        Pte[idx] = (1.0 - a_med) * Pt[idx] + a_med * S_te
        pred_te = [classes[i] for i in Pte.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred_te, index=te["ship_id"].to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any()
        sub.to_csv(SUB_ANCHOR, index=False, lineterminator="\n")
        p(f"wrote {SUB_ANCHOR.relative_to(REPO)} alpha_median={a_med} "
          f"test candidates={int(cand_te.sum())}; label counts "
          f"{sub['label'].value_counts().to_dict()}")
    else:
        p("NOT adopted: no submission_anchor.csv written (nested OOF not CI-improved).")

    p("")
    p("target-class table:")
    for r in cls_rows:
        p(f"  {r['cls']:20s} n={r['n']:4d} {r['base_f1']:.4f} -> {r['corrected_f1']:.4f}")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
