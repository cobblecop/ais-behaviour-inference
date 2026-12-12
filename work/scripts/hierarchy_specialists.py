#!/usr/bin/env python
"""HIERARCHY — two grouped specialists (stationary / fishing) + nested correction.

LABEL DISCIPLINE (W-HIER-1): train_labels.csv is read ONLY as the supervised target and the
evaluation reference for TRAIN ships. No label-derived feature, prior, threshold or pseudo-label
is created. Group 6 (FE2) encounter columns are LABEL-FREE and consumed per fold; no Group 8 /
DROP column enters any matrix (asserted). No test labels, no sample_submission labels, no
leaderboard, no external data, no token. No raw data file is modified;
outputs/submission.csv is NEVER touched.

Design (nested, E2):
  Candidate sets = TRAIN ships whose BASE argmax (a prediction, never a label) falls in
    STATIONARY {at_anchor, rendezvous_wait, drifting_breakdown, fuel_transfer}   (4-class spec)
    FISHING    {trawling, longlining, purse_seining, research_survey, mpa_fishing,
                unlicensed_fishing}                                              (6-class spec)
  Each specialist = class-balanced multiclass LightGBM on FE1 (53 KEEP + 55 REL via
  fold_relativise) + Group 6 (33 KEEP + 7 REL via g6_relativise), balanced weight *
  CONFLEARN soft_weight, fixed iteration count, NO outer early stopping.
  Correction = per-class blend on candidate ships only:
      P'[c] = (1 - alpha_c) * P_base[c] + alpha_c * P_specialist[c],  c in the group's classes,
  row renormalised; non-candidates keep base probabilities verbatim.
  Every tuned quantity (specialist config, alpha_c) is fitted on folds != k via inner
  leave-one-fold-out and applied to fold k. The concatenated held-out rows give the nested OOF.

  For a like-for-like comparison with the live Section 5 reference (0.3844) the SAME nested
  per-class multiplier + rescue-alpha tuner as work/scripts/section5_tune.py is then run on the
  corrected probabilities (and, in parallel, on the base probabilities -- reproducing 0.3844).

Adoption rule (spec): adopt only if the nested OOF beats 0.3844 with a paired-bootstrap 95% CI
excluding 0, or the two target groups improve materially without broad degradation. If adopted,
write the CANDIDATE outputs/submission_hier.csv (never outputs/submission.csv).

Run (repo root, pinned env): uv run work/scripts/hierarchy_specialists.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, log_loss,
                             precision_recall_fscore_support)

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
OVR = OUT / "ovr_ship_scores.parquet"

METRICS_CSV = OUT / "hier_metrics.csv"
CAND_CSV = OUT / "hier_candidates.csv"
SPEC_CSV = OUT / "hier_specialist.csv"
ALPHA_CSV = OUT / "hier_alphas.csv"
FOLD_CSV = OUT / "hier_fold_metrics.csv"
CLASS_CSV = OUT / "hier_per_class.csv"
CONF_CSV = OUT / "hier_confusion.csv"
BOOT_CSV = OUT / "hier_bootstrap.csv"
SUB_HIER = REPO / "outputs" / "submission_hier.csv"
LOG_PATH = OUT / "hier_output.txt"

STATIONARY = ["at_anchor", "rendezvous_wait", "drifting_breakdown", "fuel_transfer"]
FISHING = ["trawling", "longlining", "purse_seining", "research_survey", "mpa_fishing",
           "unlicensed_fishing"]
GROUPS = {"stationary": STATIONARY, "fishing": FISHING}

# Fixed, pre-registered specialist configs. The choice BETWEEN them is nested (inner folds only);
# n_estimators is fixed -- no outer early stopping anywhere.
CONFIGS = [
    dict(name="leaves15", leaves=15, lr=0.10, ff=0.8, subsample=0.9, min_child=20, max_bin=255,
         n_est=200),
    dict(name="leaves31", leaves=31, lr=0.07, ff=0.6, subsample=0.7, min_child=40, max_bin=63,
         n_est=200),
]
ALPHA_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)

# Section 5 tuner constants (identical to work/scripts/section5_tune.py -- RNG-free).
MULT_GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
LAMBDA_MULT = 0.02
MULT_ROUNDS = 4
RESCUE_ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)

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


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def main() -> int:
    banner("HIERARCHY — grouped stationary/fishing specialists (SEED=20261210)")
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    g6mod = load_module("g6_ablation", REPO / "work" / "scripts" / "g6_ablation.py")
    cl = load_module("conflearn", REPO / "work" / "scripts" / "conflearn.py")
    fe1 = bm.load_fe1_module()

    for f in (BASE_OOF, BASE_TEST, FE1_BASE, FE1_RAW, G6_PARQUET, CLEAN, FOLDS_CSV, OVR):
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
    p(f"train={len(y)} classes={n_class} folds={fold_ids} "
      f"soft_weight mean={soft.mean():.4f} min={soft.min():.4f}")

    oof = pd.read_parquet(BASE_OOF).set_index("ship_id").loc[ships_tr]
    assert (oof["y"].to_numpy() == y).all() and (oof["fold"].to_numpy() == folds).all()
    P = oof[[f"p_{c}" for c in classes]].to_numpy()
    base_pred = P.argmax(1)
    base_f1 = macro_f1(y, base_pred, labels)
    assert abs(base_f1 - 0.3791) < 5e-4, f"base OOF must reproduce 0.3791 (got {base_f1:.6f})"
    p(f"base argmax nested-baseline OOF macro-F1 = {base_f1:.4f}")

    # rescue_assist OVR score (same Section 5 input)
    ovr = pd.read_parquet(OVR)
    s_rescue = (ovr.loc[ovr["split"] == "train"].set_index("ship_id")
                .reindex(ships_tr)["ovr_rescue_assist"].to_numpy().astype(float))
    assert not np.isnan(s_rescue).any()
    j_rescue = cls_idx["rescue_assist"]

    # ---------------------------------------------------------------- 1. candidate sets
    banner("1. candidate sets from BASE argmax (predictions, not labels)")
    group_idx = {g: [cls_idx[c] for c in cs] for g, cs in GROUPS.items()}
    cand = {g: np.isin(base_pred, group_idx[g]) for g in GROUPS}
    assert not (cand["stationary"] & cand["fishing"]).any(), "candidate groups must be disjoint"
    cand_rows = []
    for g in GROUPS:
        m = cand[g]
        rows = dict(group=g, n_candidates=int(m.sum()),
                    n_train=int(len(y)), share=round(float(m.mean()), 4))
        for c in GROUPS[g]:
            rows[f"true_{c}"] = int((y[m] == cls_idx[c]).sum())
        rows["true_outside_group"] = int((~np.isin(y[m], group_idx[g])).sum())
        cand_rows.append(rows)
        p(f"  {g:10s}: {int(m.sum()):5d} of {len(y)} candidates; true labels in group "
          f"{int(np.isin(y[m], group_idx[g]).sum())}, outside {rows['true_outside_group']}")
    noncand = ~cand["stationary"] & ~cand["fishing"]
    p(f"  non-candidates (kept at base probs): {int(noncand.sum())}")
    pd.DataFrame(cand_rows).to_csv(CAND_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- feature assembly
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

    p(f"feature matrix: {len(keep1)} KEEP + {len(rel1)} REL (FE1) + {len(keep6)} KEEP + "
      f"{len(rel6)} REL (G6) = {len(keep1) + len(rel1) + len(keep6) + len(rel6)} columns")

    def fit_specialist(X, group, sel_local, cfg):
        """Multiclass LGBM on selected candidate rows; rows with a label outside the group are
        dropped from the specialist target (the base keeps their mass untouched)."""
        rr = tr_pos[sel_local]
        gi = {c: i for i, c in enumerate(group_idx[group])}
        yl = np.array([gi.get(v, -1) for v in y[sel_local]])
        keep = yl >= 0
        Xtr, _ = bm.as_categorical(X.iloc[rr[keep]].reset_index(drop=True),
                                   X.iloc[rr[keep]].reset_index(drop=True))
        w = bm.balanced_weights(yl[keep]) * soft[sel_local][keep]
        clf = bm.fit_lgb(Xtr, yl[keep], w, len(group_idx[group]), leaves=cfg["leaves"],
                         lr=cfg["lr"], ff=cfg["ff"], subsample=cfg["subsample"],
                         min_child=cfg["min_child"], max_bin=cfg["max_bin"],
                         n_est=cfg["n_est"])
        return clf, keep

    def spec_probs_18(clf, X, rows_local, group):
        rr = tr_pos[rows_local]
        Xq, _ = bm.as_categorical(X.iloc[rr].reset_index(drop=True),
                                  X.iloc[rr].reset_index(drop=True))
        pr = clf.predict_proba(Xq)
        out = np.zeros((len(rr), n_class))
        for col, lc in enumerate(clf.classes_):
            out[:, group_idx[group][int(lc)]] = pr[:, col]
        return out

    def apply_group(Pmat, rows_local, S, group, alphas):
        """Per-class blend on `rows_local` rows of Pmat (in place copy), row-renormalised."""
        Pc = Pmat.copy()
        for c, a in zip(group_idx[group], alphas):
            if a > 0:
                Pc[rows_local, c] = ((1.0 - a) * Pmat[rows_local, c]
                                     + a * S[:, c])
        tot = Pc[rows_local].sum(axis=1, keepdims=True)
        Pc[rows_local] = Pc[rows_local] / np.maximum(tot, 1e-12)
        return Pc

    # ---------------------------------------------------------------- nested outer loop
    banner("2. nested outer folds (inner leave-one-fold-out for config + per-class alphas)")
    PC = P.copy()               # corrected nested probabilities
    tuned_corr = np.zeros(len(y), dtype=int)
    tuned_base = np.zeros(len(y), dtype=int)
    alpha_rows, spec_rows, fold_rows = [], [], []
    cfg_votes = {g: {c["name"]: 0 for c in CONFIGS} for g in GROUPS}
    W_all, A_all = [], []

    for k in fold_ids:
        as_train = np.zeros(len(base), dtype=bool)
        as_train[tr_pos[folds != k]] = True
        Xf = build(as_train)
        pool_local = np.where(folds != k)[0]
        va_local = np.where(folds == k)[0]
        inner = [j for j in fold_ids if j != k]

        # inner specialist probabilities for the pool (both groups, one model per inner fold)
        Sinner = {g: {} for g in GROUPS}
        configs_chosen = {}
        for g in GROUPS:
            # --- nested config selection: mean inner-OOF logloss over the group's own labels
            loss_by_cfg = {}
            for cfg in CONFIGS:
                losses = []
                for j in inner:
                    fit_sel = pool_local[cand[g][pool_local] & (folds[pool_local] != j)]
                    clf_j, keep = fit_specialist(Xf, g, fit_sel, cfg)
                    pr_rows = pool_local[cand[g][pool_local] & (folds[pool_local] == j)]
                    gi = {c: i for i, c in enumerate(group_idx[g])}
                    yl = np.array([gi.get(v, -1) for v in y[pr_rows]])
                    ok = yl >= 0
                    if ok.any():
                        Xq, _ = bm.as_categorical(
                            Xf.iloc[tr_pos[pr_rows[ok]]].reset_index(drop=True),
                            Xf.iloc[tr_pos[pr_rows[ok]]].reset_index(drop=True))
                        pr = clf_j.predict_proba(Xq)
                        losses.append(log_loss(yl[ok], pr, labels=list(range(len(gi)))))
                loss_by_cfg[cfg["name"]] = float(np.mean(losses)) if losses else np.inf
            best_cfg = min(CONFIGS, key=lambda c: loss_by_cfg[c["name"]])
            configs_chosen[g] = best_cfg
            cfg_votes[g][best_cfg["name"]] += 1
            p(f"  fold {k} {g:10s} config={best_cfg['name']} "
              f"inner logloss={ {n: round(v, 4) for n, v in loss_by_cfg.items()} }")
            # --- inner specialist OOF probabilities for the pool with the chosen config
            for j in inner:
                fit_sel = pool_local[cand[g][pool_local] & (folds[pool_local] != j)]
                clf_j, _ = fit_specialist(Xf, g, fit_sel, best_cfg)
                pr_rows = pool_local[cand[g][pool_local] & (folds[pool_local] == j)]
                Sinner[g][j] = (pr_rows, spec_probs_18(clf_j, Xf, pr_rows, g))

        # --- per-class alpha tuning on the pool (alternating coordinate ascent, 2 rounds)
        def _stack(d):
            rows = np.concatenate([d[j][0] for j in inner])
            S = np.concatenate([d[j][1] for j in inner], axis=0)
            order = np.argsort(rows)
            return rows[order], S[order]

        STACK = {g: _stack(Sinner[g]) for g in GROUPS}

        def pool_probs(state):
            Pc = P.copy()
            for g in GROUPS:
                rows_local, S = STACK[g]
                Pc = apply_group(Pc, rows_local, S, g, state[g])
            return Pc

        state = {g: np.zeros(len(group_idx[g])) for g in GROUPS}
        best_score = macro_f1(y[pool_local], pool_probs(state)[pool_local].argmax(1), labels)
        for _ in range(2):
            for g in GROUPS:
                for j in range(len(state[g])):
                    cand_scores = []
                    for a in ALPHA_GRID:
                        trial = state[g].copy()
                        trial[j] = a
                        old = state[g]
                        state[g] = trial
                        s = macro_f1(y[pool_local],
                                     pool_probs(state)[pool_local].argmax(1), labels)
                        state[g] = old
                        cand_scores.append((float(a), s))
                    a_best, s_best = max(cand_scores, key=lambda t: t[1])
                    state[g][j] = a_best
                    best_score = max(best_score, s_best)
        for g in GROUPS:
            p(f"  fold {k} {g:10s} alphas="
              + ", ".join(f"{c}={a:.1f}" for c, a in zip(GROUPS[g], state[g])))

        # --- final specialist on the full pool -> fold k corrected probabilities
        Pc_va = P.copy()
        for g in GROUPS:
            fit_sel = pool_local[cand[g][pool_local]]
            clf_k, _ = fit_specialist(Xf, g, fit_sel, configs_chosen[g])
            pr_rows = va_local[cand[g][va_local]]
            Sva = spec_probs_18(clf_k, Xf, pr_rows, g)
            Pc_va = apply_group(Pc_va, pr_rows, Sva, g, state[g])
            # specialist-alone diagnostics on fold k's group candidates
            gi = {c: i for i, c in enumerate(group_idx[g])}
            inlab = np.array([v in gi for v in y[pr_rows]])
            if inlab.any():
                sp_global = Sva[inlab].argmax(1)  # already in global 18-class index space
                acc_spec = float((sp_global == y[pr_rows][inlab]).mean())
                acc_base = float((base_pred[pr_rows][inlab] == y[pr_rows][inlab]).mean())
                spec_rows.append(dict(fold=int(k), group=g, n=int(inlab.sum()),
                                      specialist_only_acc=round(acc_spec, 4),
                                      base_acc_same_rows=round(acc_base, 4),
                                      mean_max_prob=round(float(Sva[inlab].max(1).mean()), 4),
                                      config=configs_chosen[g]["name"]))
        PC[va_local] = Pc_va[va_local]

        # --- Section 5 nested tuner on corrected probs and on base probs (reproduces 0.3844)
        def fit_multipliers(yt, Pt, sr):
            w = np.ones(n_class)
            alpha_r = 0.0

            def score_of(wv, av):
                S = Pt * wv
                S[:, j_rescue] = S[:, j_rescue] + av * sr
                return (macro_f1(yt, S.argmax(1), labels)
                        - LAMBDA_MULT * float(np.sum(np.log(wv) ** 2)))

            best = score_of(w, alpha_r)
            for _ in range(MULT_ROUNDS):
                for c in range(n_class):
                    cands = [(gm, score_of(np.where(np.arange(n_class) == c, gm, w), alpha_r))
                             for gm in MULT_GRID]
                    g_best, s_best = max(cands, key=lambda t: t[1])
                    w[c] = g_best
                    best = max(best, s_best)
                for a in RESCUE_ALPHA_GRID:
                    s = score_of(w, a)
                    if s > best:
                        best, alpha_r = s, a
            return w, alpha_r

        w_c, a_c = fit_multipliers(y[pool_local], PC[pool_local], s_rescue[pool_local])
        w_b, a_b = fit_multipliers(y[pool_local], P[pool_local], s_rescue[pool_local])
        for Pmat, w, a, out in ((PC, w_c, a_c, tuned_corr), (P, w_b, a_b, tuned_base)):
            S = Pmat[va_local] * w
            S[:, j_rescue] += a * s_rescue[va_local]
            out[va_local] = S.argmax(1)
        W_all.append(w_c)
        A_all.append(a_c)

        alpha_rows.append(dict(fold=int(k), **{
            f"alpha_{g}_{c}": float(a) for g in GROUPS
            for c, a in zip(GROUPS[g], state[g])}))
        fold_rows.append(dict(
            fold=int(k), n=int(len(va_local)),
            n_cand_stationary=int(cand["stationary"][va_local].sum()),
            n_cand_fishing=int(cand["fishing"][va_local].sum()),
            base_macro_f1=round(macro_f1(y[va_local], base_pred[va_local], labels), 4),
            corrected_macro_f1=round(macro_f1(y[va_local], PC[va_local].argmax(1), labels), 4),
            corr_tuned_macro_f1=round(macro_f1(y[va_local], tuned_corr[va_local], labels), 4),
            s5_tuned_macro_f1=round(macro_f1(y[va_local], tuned_base[va_local], labels), 4)))
        p(f"  fold {k}: base={fold_rows[-1]['base_macro_f1']:.4f} "
          f"corrected={fold_rows[-1]['corrected_macro_f1']:.4f} "
          f"corr+tuned={fold_rows[-1]['corr_tuned_macro_f1']:.4f} "
          f"s5={fold_rows[-1]['s5_tuned_macro_f1']:.4f}")

    corr_pred = PC.argmax(1)
    corr_f1 = macro_f1(y, corr_pred, labels)
    corr_tuned_f1 = macro_f1(y, tuned_corr, labels)
    s5_f1 = macro_f1(y, tuned_base, labels)
    p("")
    p(f"nested OOF macro-F1: base={base_f1:.4f}  corrected={corr_f1:.4f} "
      f"({corr_f1 - base_f1:+.4f})  corr+tuned={corr_tuned_f1:.4f} "
      f"({corr_tuned_f1 - s5_f1:+.4f} vs Section5)  Section5={s5_f1:.4f}")

    # ---------------------------------------------------------------- bootstrap
    banner("3. paired bootstrap (1,000 resamples, seed 20261210)")
    b_corr = cl.bootstrap_paired(y, base_pred, corr_pred, labels, n_boot=N_BOOT, seed=SEED)
    b_ct = cl.bootstrap_paired(y, tuned_base, tuned_corr, labels, n_boot=N_BOOT, seed=SEED)
    b_ct_base = cl.bootstrap_paired(y, base_pred, tuned_corr, labels, n_boot=N_BOOT, seed=SEED)
    for name, b in (("corrected_vs_base", b_corr), ("corr_tuned_vs_section5", b_ct),
                    ("corr_tuned_vs_base", b_ct_base)):
        p(f"  {name:24s} delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] "
          f"p>0={b['p_gt_0']}")
    pd.DataFrame([dict(comparison=n, **b) for n, b in
                  (("corrected_vs_base", b_corr), ("corr_tuned_vs_section5", b_ct),
                   ("corr_tuned_vs_base", b_ct_base))]).to_csv(
        BOOT_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- per class / confusion
    banner("4. per-class and confusion deltas")
    cols = {"base": base_pred, "corrected": corr_pred, "corr_tuned": tuned_corr,
            "s5_tuned": tuned_base}
    f1s = {}
    for name, pred in cols.items():
        pr, rc, f1, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                          zero_division=0)
        f1s[name] = (pr, rc, f1, sup)
    per_class = pd.DataFrame(dict(
        cls=classes, n=f1s["base"][3].astype(int),
        base_f1=np.round(f1s["base"][2], 4),
        corrected_f1=np.round(f1s["corrected"][2], 4),
        corrected_delta=np.round(f1s["corrected"][2] - f1s["base"][2], 4),
        corr_tuned_f1=np.round(f1s["corr_tuned"][2], 4),
        corr_tuned_delta=np.round(f1s["corr_tuned"][2] - f1s["s5_tuned"][2], 4),
        s5_tuned_f1=np.round(f1s["s5_tuned"][2], 4)))
    per_class.to_csv(CLASS_CSV, index=False, lineterminator="\n")

    conf_rows = []
    for g in GROUPS:
        gi = group_idx[g]
        for name in ("base", "corrected", "corr_tuned"):
            cm = confusion_matrix(y, cols[name], labels=gi)
            for i, c in enumerate(GROUPS[g]):
                conf_rows.append(dict(group=g, kind=name, true=c,
                                      **{c2: int(cm[i, j]) for j, c2 in enumerate(GROUPS[g])},
                                      n=int(cm[i].sum())))
    # cross-group leakage of candidates
    for g in GROUPS:
        for name in ("base", "corrected", "corr_tuned"):
            m = cand[g]
            away = int((~np.isin(cols[name][m], group_idx[g])).sum())
            conf_rows.append(dict(group=g, kind=name, true="(any in group)",
                                  **{c2: 0 for c2 in GROUPS[g]}, n=away,
                                  note="predicted outside the group"))
    pd.DataFrame(conf_rows).to_csv(CONF_CSV, index=False, lineterminator="\n")
    pd.DataFrame(spec_rows).to_csv(SPEC_CSV, index=False, lineterminator="\n")
    pd.DataFrame(alpha_rows).to_csv(ALPHA_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")

    p("target-class F1 (base -> corrected -> corr+tuned (delta vs s5)):")
    for g in GROUPS:
        for c in GROUPS[g]:
            r = per_class[per_class.cls == c].iloc[0]
            p(f"  {c:20s} n={int(r.n):4d} {r.base_f1:.4f} -> {r.corrected_f1:.4f} "
              f"({r.corrected_delta:+.4f}) -> {r.corr_tuned_f1:.4f} "
              f"({r.corr_tuned_delta:+.4f})")
    p("dominant confusion triangles (true -> pred), base -> corrected -> corr+tuned:")
    for g in GROUPS:
        for name in ("base", "corrected", "corr_tuned"):
            cm = confusion_matrix(y, cols[name], labels=group_idx[g])
            off = int(cm.sum() - np.trace(cm))
            p(f"  {g:10s} {name:10s} in-group errors={off}")

    # ---------------------------------------------------------------- adoption
    banner("5. adoption decision")
    beats = bool(corr_tuned_f1 > 0.3844)
    ci_excl = bool(b_ct["lo"] > 0)
    adopted = bool(beats and ci_excl)
    p(f"corr+tuned {corr_tuned_f1:.4f} > 0.3844: {beats}; CI vs Section5 excludes 0: {ci_excl} "
      f"([{b_ct['lo']:+.5f},{b_ct['hi']:+.5f}]) -> adopted={adopted}")
    in_group_gain = {g: float(np.mean([
        f1s["corr_tuned"][2][cls_idx[c]] - f1s["base"][2][cls_idx[c]] for c in GROUPS[g]]))
        for g in GROUPS}
    p("mean in-group F1 change (corr+tuned vs base): "
      + ", ".join(f"{g}={v:+.4f}" for g, v in in_group_gain.items()))

    metrics = pd.DataFrame([
        dict(model="base_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="hier_corrected_nested", oof_macro_f1=round(corr_f1, 4)),
        dict(model="hier_corrected_plus_section5_nested", oof_macro_f1=round(corr_tuned_f1, 4)),
        dict(model="section5_reference_nested", oof_macro_f1=round(s5_f1, 4)),
        dict(model="section5_live_reference", oof_macro_f1=0.3844),
        dict(model="delta_corrected_vs_base", oof_macro_f1=round(corr_f1 - base_f1, 5)),
        dict(model="delta_corr_tuned_vs_section5", oof_macro_f1=round(corr_tuned_f1 - s5_f1, 5)),
        dict(model="adopted", oof_macro_f1=float(adopted)),
    ])
    metrics.to_csv(METRICS_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- candidate submission
    if adopted:
        banner("6. ADOPTED -> writing CANDIDATE outputs/submission_hier.csv")
        as_all = tr_mask.copy()
        Xall = build(as_all)
        Pt_df = pd.read_parquet(BASE_TEST).set_index("ship_id")
        te_ships = ships_all[te_pos]
        Pt = Pt_df.loc[te_ships][[f"p_{c}" for c in classes]].to_numpy()
        pred_te_base = Pt.argmax(1)
        Pte = Pt.copy()
        for g in GROUPS:
            cfg_names = [r["config"] for r in spec_rows if r["group"] == g]
            cfg = next(c for c in CONFIGS if c["name"] == max(set(cfg_names), key=cfg_names.count))
            a_med = np.median(np.array([[r[f"alpha_{g}_{c}"] for c in GROUPS[g]]
                                        for r in alpha_rows]), axis=0)
            fit_sel = np.where(cand[g])[0]
            clf_all, _ = fit_specialist(Xall, g, fit_sel, cfg)
            sel_te = np.isin(pred_te_base, group_idx[g])
            pr_rows = te_pos[sel_te]
            if len(pr_rows):
                Xq, _ = bm.as_categorical(Xall.iloc[pr_rows].reset_index(drop=True),
                                          Xall.iloc[pr_rows].reset_index(drop=True))
                prm = clf_all.predict_proba(Xq)
                S = np.zeros((len(pr_rows), n_class))
                for col, lc in enumerate(clf_all.classes_):
                    S[:, group_idx[g][int(lc)]] = prm[:, col]
                loc = np.where(sel_te)[0]
                Pte = apply_group(Pte, loc, S, g, a_med)
            p(f"  test {g:10s} candidates={int(sel_te.sum())} config={cfg['name']} "
              f"alphas={dict(zip(GROUPS[g], np.round(a_med, 3)))}")
        w_med = np.median(np.array(W_all), axis=0)
        a_rescue_med = float(np.median(np.array(A_all)))
        s_res_te = (ovr.set_index("ship_id").reindex(te_ships)["ovr_rescue_assist"]
                    .to_numpy().astype(float))
        S_te = Pte * w_med
        S_te[:, j_rescue] += a_rescue_med * s_res_te
        pred_te = S_te.argmax(1)
        pred_labels = [classes[i] for i in pred_te]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"], "label": pd.Series(pred_labels,
                                                                  index=te_ships)
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"])
        assert sub["label"].isin(classes).all() and not sub["label"].isna().any()
        assert not sub.isna().any().any()
        sub.to_csv(SUB_HIER, index=False, lineterminator="\n")
        p(f"  wrote {SUB_HIER.relative_to(REPO)} {sub.shape}; label counts "
          f"{sub['label'].value_counts().to_dict()}")
    else:
        p("NOT adopted: no submission_hier.csv written; outputs/submission.csv untouched.")

    LOG_PATH.write_text("\n".join(LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
