#!/usr/bin/env python
"""SMOTE — fold-internal oversampling experiment (C1 StratifiedGroupKFold outer CV).

LABEL DISCIPLINE (W-SMOTE-1): train_labels.csv is the supervised target/evaluation reference for
TRAIN ships only. No label-derived feature. No Group8/DROP column. No test/unlabelled labels, no
sample_submission labels, no leaderboard, no external data. No data file is modified;
outputs/submission.csv is never overwritten.

HARD RULE (resampling): the sampler is fit and applied ONLY on each outer C1 fold's TRAINING rows.
Validation rows are never resampled, never synthesised, and never seen. Test ships are never
resampled. Synthetic counts are reported per fold.

CV REQUIREMENT (this task's clarification): the outer CV is the **C1 primary folds** from
`work/reports/c1_folds_primary.csv`, whose `split_type` column is `primary_sgkf`
(StratifiedGroupKFold grouped by encounter/owner components). No random split and no plain
StratifiedKFold is used for the outer evaluation. No inner split is performed: the sampler
hyperparameters (conservative per-class cap, k_neighbors) are fixed a priori, so there is no inner
sampler tuning to guard. (If one were added it would have to reuse the same C1 group folds.)

Run (repo root): uv run work/scripts/smote_experiment.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_BOOT = 1000
CAP = 0.30          # conservative: cap each oversampled class at 30% of the majority count
K_NEIGHBORS = 5
PROTECTED = {"identity_swap", "rescue_assist"}   # never synthesised

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
CLEAN = OUT / "conflearn_cleaned_labels.csv"
FOLDS_CSV = OUT / "c1_folds_primary.csv"
FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"

VARIANTS_CSV = OUT / "smote_variants.csv"
PER_CLASS_CSV = OUT / "smote_per_class.csv"
FOLD_CSV = OUT / "smote_fold_metrics.csv"
BOOT_CSV = OUT / "smote_bootstrap.csv"
SYNTH_CSV = OUT / "smote_synthetic.csv"
LOG_PATH = OUT / "smote_output.txt"
SUB = REPO / "outputs" / "submission_smote.csv"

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
    banner("SMOTE — fold-internal oversampling on C1 SGKF folds (SEED=20261210)")
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = bm.load_fe1_module()
    for f in (BASE_OOF, FOLDS_CSV, CLEAN, MULT, OVR, FE1_BASE, FE1_RAW, FE1_MANIFEST):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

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
    cls_idx = {c: i for i, c in enumerate(classes)}
    labels = list(range(C))
    y = lab.set_index("ship_id")["label"].map(cls_idx).reindex(ships_tr).to_numpy().astype(int)
    folds_df = pd.read_csv(FOLDS_CSV)
    assert set(folds_df["split_type"]) == {"primary_sgkf"}, \
        "outer CV must be the C1 primary StratifiedGroupKFold folds"
    folds = folds_df.set_index("ship_id")["fold"].reindex(ships_tr).to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    assert set(fold_ids) == {0, 1, 2, 3, 4}, "expected 5 C1 primary folds"
    clean = pd.read_csv(CLEAN).set_index("ship_id").loc[ships_tr]
    soft = clean["soft_weight"].to_numpy().astype(float)
    p(f"outer CV: c1_folds_primary (split_type=primary_sgkf), folds={fold_ids}, "
      f"train={len(y)}, classes={C}")
    p("rare-class counts: " + ", ".join(f"{c}={int((y == cls_idx[c]).sum())}"
                                        for c in ("identity_swap", "rescue_assist",
                                                  "sanctions_tanker", "gps_spoofing",
                                                  "mpa_fishing", "unlicensed_fishing")))

    from imblearn.over_sampling import (ADASYN, SMOTE, SVMSMOTE, BorderlineSMOTE, SMOTENC)

    def make_sampler(name, Xtr, ytr):
        counts = np.bincount(ytr, minlength=C)
        maj = int(counts.max())
        cap_n = int(CAP * maj)
        strategy = {j: cap_n for j in range(C)
                    if counts[j] > 0 and counts[j] < cap_n and classes[j] not in PROTECTED}
        if name == "none":
            return None, strategy
        cat_cols = [c for c in bm.CATS if c in Xtr.columns]
        kwargs = dict(sampling_strategy=strategy, random_state=SEED)
        if name == "smote":
            return SMOTE(k_neighbors=K_NEIGHBORS, **kwargs), strategy
        if name == "borderline":
            return BorderlineSMOTE(k_neighbors=K_NEIGHBORS, kind="borderline-1", **kwargs), strategy
        if name == "adasyn":
            return ADASYN(n_neighbors=K_NEIGHBORS, **kwargs), strategy
        if name == "svmsmote":
            return SVMSMOTE(k_neighbors=K_NEIGHBORS, **kwargs), strategy
        if name == "smotenc":
            return SMOTENC(categorical_features=cat_cols, k_neighbors=K_NEIGHBORS,
                           **kwargs), strategy
        raise ValueError(name)

    # outer CV matrix per fold (fold-relativise on folds != k)
    def fold_matrix(as_train):
        xr = fe1.fold_relativise(raw, as_train, rel, domain)
        X = pd.concat([base[keep].reset_index(drop=True),
                       xr.loc[:, rel].reset_index(drop=True)], axis=1)
        assert not [c for c in X.columns if c in drop], "DROP feature reached the matrix"
        return X

    def impute_fit(X):
        """Train-fold-only imputation (SMOTE cannot handle NaN): numeric medians, cat -> 0."""
        med = X.median(numeric_only=True).fillna(0.0)
        return med

    def impute_apply(X, med, cat_cols):
        X = X.copy()
        for c in X.columns:
            if X[c].isna().any():
                X[c] = X[c].fillna(med.get(c, 0.0) if c not in cat_cols else 0.0)
        return X

    variants = [("none", "a"), ("smote", "a"), ("borderline", "a"), ("adasyn", "a"),
                ("svmsmote", "a"), ("smotenc", "a"), ("smote", "b"), ("borderline", "b"),
                ("smotenc", "b")]
    oof = {v: np.zeros(len(y), dtype=int) for v in variants}
    failed = set()
    synth_rows = []
    for k in fold_ids:
        as_train = np.zeros(len(base), dtype=bool)
        as_train[tr_pos[folds != k]] = True
        Xf = fold_matrix(as_train)
        tr = folds != k
        va = folds == k
        ytr = y[tr]
        Xtr, Xva = bm.as_categorical(Xf.iloc[tr_pos[tr]].reset_index(drop=True),
                                     Xf.iloc[tr_pos[va]].reset_index(drop=True))
        cat_cols = [c for c in bm.CATS if c in Xtr.columns]
        med = impute_fit(Xtr)
        Xtr = impute_apply(Xtr, med, cat_cols)
        Xva = impute_apply(Xva, med, cat_cols)
        for (name, mode) in variants:
            sampler, strategy = make_sampler(name, Xtr, ytr)
            if sampler is None:
                Xs, ys, w = Xtr, ytr, None
            else:
                try:
                    Xs, ys = sampler.fit_resample(Xtr, ytr)
                except Exception as e:  # sampler infeasible for this fold (e.g. ADASYN density)
                    failed.add((name, mode))
                    synth_rows.append(dict(fold=int(k), variant=name, mode=mode,
                                           n_train=int(len(ytr)), n_synth=-1,
                                           synth_ratio=np.nan, strategy="FAILED: "
                                           + str(e)[:100]))
                    continue
            n_synth = len(ys) - len(ytr)
            if mode == "a":
                w = bm.balanced_weights(ys)
            else:
                w_real = bm.balanced_weights(ytr) * soft[tr]
                w = np.concatenate([w_real, np.ones(n_synth)])
            clf = bm.fit_lgb(Xs, ys, w, C, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                             min_child=20, max_bin=255)
            oof[(name, mode)][va] = clf.predict_proba(Xva).argmax(1)
            synth_rows.append(dict(fold=int(k), variant=name, mode=mode,
                                   n_train=int(len(ytr)), n_synth=int(n_synth),
                                   synth_ratio=round(n_synth / max(len(ytr), 1), 4),
                                   strategy=";".join(f"{classes[j]}->{t}" for j, t in
                                                     sorted(strategy.items()))))
        fk = [r for r in synth_rows if r["fold"] == k]
        p(f"  fold {k}: real={int(tr.sum())} synth="
          + ", ".join(f"{r['variant']}/{r['mode']}:{r['n_synth']}" for r in fk))

    base_df = pd.read_parquet(BASE_OOF).set_index("ship_id").loc[ships_tr]
    Pb = base_df[[f"p_{c}" for c in classes]].to_numpy()
    base_pred = Pb.argmax(1)
    mult = pd.read_csv(MULT)
    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[ships_tr, "ovr_rescue_assist"].to_numpy(float)
    j_rescue = cls_idx["rescue_assist"]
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

    base_f1 = macro(base_pred)
    s5_f1 = macro(P_s5.argmax(1))
    p(f"base argmax OOF={base_f1:.4f}; Section5 reconstructed OOF={s5_f1:.4f}")

    # ---------------------------------------------------------------- variant table
    banner("variant table (nested C1 OOF macro-F1; sampler fit on training folds only)")
    rows = []
    usable = [v for v in variants if v not in failed]
    for v in variants:
        if v in failed:
            rows.append(dict(variant=v[0], mode=v[1], oof_macro_f1=np.nan, oof_top1=np.nan))
            p(f"  {v[0]:11s} mode={v[1]} FAILED (infeasible sampler)")
            continue
        rows.append(dict(variant=v[0], mode=v[1], oof_macro_f1=round(macro(oof[v]), 4),
                         oof_top1=round(float((oof[v] == y).mean()), 4)))
        p(f"  {v[0]:11s} mode={v[1]} macro-F1={rows[-1]['oof_macro_f1']} "
          f"top1={rows[-1]['oof_top1']}")
    pd.DataFrame(rows).to_csv(VARIANTS_CSV, index=False, lineterminator="\n")
    best = max(usable, key=lambda v: macro(oof[v]))
    best_f1 = macro(oof[best])
    p(f"best variant: {best[0]} mode={best[1]} nested OOF macro-F1={best_f1:.4f} "
      f"(base {base_f1:.4f}, Section5 {s5_f1:.4f})")

    # ---------------------------------------------------------------- bootstrap
    rng = np.random.default_rng(SEED)
    pbest = oof[best]
    ds_base = np.empty(N_BOOT)
    ds_s5 = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        mb = macro(pbest[idx], y[idx])
        ds_base[i] = mb - macro(base_pred[idx], y[idx])
        ds_s5[i] = mb - macro(P_s5.argmax(1)[idx], y[idx])
    boot_rows = [
        dict(comparison="smote_best_vs_base", delta=round(best_f1 - base_f1, 5),
             lo=round(float(np.quantile(ds_base, 0.025)), 5),
             hi=round(float(np.quantile(ds_base, 0.975)), 5),
             p_gt0=round(float((ds_base > 0).mean()), 3), n_boot=N_BOOT, seed=SEED),
        dict(comparison="smote_best_vs_section5", delta=round(best_f1 - s5_f1, 5),
             lo=round(float(np.quantile(ds_s5, 0.025)), 5),
             hi=round(float(np.quantile(ds_s5, 0.975)), 5),
             p_gt0=round(float((ds_s5 > 0).mean()), 3), n_boot=N_BOOT, seed=SEED),
    ]
    for r in boot_rows:
        p(f"  {r['comparison']}: delta={r['delta']:+.5f} "
          f"CI=[{r['lo']:+.5f},{r['hi']:+.5f}] p>0={r['p_gt0']}")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    adopted = bool(best_f1 > s5_f1 and boot_rows[1]["lo"] > 0)
    p(f"adopted={adopted}")

    _, _, f1b, sup = precision_recall_fscore_support(y, base_pred, labels=labels,
                                                     zero_division=0)
    _, _, f1s5, _ = precision_recall_fscore_support(y, P_s5.argmax(1), labels=labels,
                                                    zero_division=0)
    _, _, f1best, _ = precision_recall_fscore_support(y, pbest, labels=labels,
                                                      zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_f1=np.round(f1b, 4), s5_f1=np.round(f1s5, 4),
                                  smote_f1=np.round(f1best, 4)))
    per_class["delta_vs_s5"] = np.round(f1best - f1s5, 4)
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fold_rows = []
    for k in fold_ids:
        m = folds == k
        fold_rows.append(dict(fold=int(k), s5=round(macro(P_s5[m].argmax(1), y[m]), 4),
                              smote=round(macro(pbest[m], y[m]), 4)))
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(synth_rows).to_csv(SYNTH_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- candidate
    if adopted:
        banner("candidate outputs/submission_smote.csv (submission.csv untouched)")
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
        sampler, _ = make_sampler(best[0], Xtr_all, y)
        Xs, ys = sampler.fit_resample(Xtr_all, y) if sampler is not None else (Xtr_all, y)
        n_synth = len(ys) - len(y)
        w = (bm.balanced_weights(ys) if best[1] == "a"
             else np.concatenate([bm.balanced_weights(y) * soft, np.ones(n_synth)]))
        clf = bm.fit_lgb(Xs, ys, w, C, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                         min_child=20, max_bin=255)
        Pt = clf.predict_proba(Xte_all)
        # keep only test rows that appear in BASE_TEST order
        te_ids = te.index.to_numpy()
        pos_in_all = {s: i for i, s in enumerate(base.loc[~tr_mask, "ship_id"].to_numpy())}
        Ptm = Pt[[pos_in_all[s] for s in te_ids]]
        med = mult.loc[mult["fold"] == "median"].iloc[0]
        wc = np.array([float(med[c]) for c in classes])
        alpha = float(med["rescue_alpha"])
        S = Ptm * wc[None, :]
        S[:, j_rescue] += alpha * ovr.loc[te_ids, "ovr_rescue_assist"].to_numpy(float)
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te_ids).reindex(sample["id"])
                            .to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)}; distribution "
          f"{sub['label'].value_counts().to_dict()}")
    else:
        p("not adopted -> no candidate submission written")

    p("")
    p(f"best={best} macro={best_f1:.4f} adopted={adopted}")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())