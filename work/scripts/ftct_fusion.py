#!/usr/bin/env python
"""FTCT — fuel_transfer / catch_transshipment late-fusion + pairwise consistency.

Extends the adopted Section 5 nested tuner (work/scripts/section5_tune.py) with two extra
per-class additive alphas (fuel_transfer, catch_transshipment) that consume the PAIRWISE edge
detector's per-ship scores, jointly tuned with the existing per-class multipliers and the
rescue_assist OVR alpha. It also evaluates a label-free pairwise-consistency post-rule.

LABEL DISCIPLINE (E1-E10): train_labels.csv is read ONLY as the supervised target and the
evaluation reference for TRAIN ships. No label-derived feature is created; the FT/CT edge scores
are PREDICTIONS from the PAIRWISE detectors (train ships use OOF edge scores, BB ships use
full-fit edge scores). No test labels, no sample_submission labels, no leaderboard, no external
data, no token. No raw data file is modified.

Protocol (E2 nested), identical to Section 5:
  outer = C1 primary folds (0..4). For each outer fold k, EVERY tuned quantity (per-class
  multipliers w_c, rescue alpha, FT alpha, CT alpha, and the consistency thresholds tau_ft/tau_ct)
  is fitted on the OTHER folds only by coordinate ascent on fixed grids with a log-space L2
  shrinkage on the multipliers; it is then applied to fold k. The concatenated held-out
  predictions give the nested OOF macro-F1. The final test rule uses the elementwise MEDIAN of the
  per-fold parameters (robust, honest). No full-OOF / leaderboard tuning drives any decision.

Adoption rule: adopt the FT/CT boost / consistency only if the nested OOF macro-F1 improves AND a
paired bootstrap (1,000 resamples, seed 20261210) gives a 95% CI for the delta that excludes 0, or
if the targeted fuel_transfer/catch_transshipment F1 improves materially. If not adopted, the
submission is left untouched.

Deterministic: no RNG except the seed-fixed bootstrap. Two-run byte-identity is verified by md5.

Run (repo root, pinned env):  uv run work/scripts/ftct_fusion.py   (or .venv/bin/python ...)
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
FEAT = REPO / "work" / "features"
SEED = 20261210

OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
OVR = OUT / "ovr_ship_scores.parquet"
SHIP = FEAT / "pairwise_ship_scores.parquet"
EDGES = FEAT / "pairwise_edges.parquet"

SUB = REPO / "outputs" / "submission.csv"
SUB_PRE = REPO / "outputs" / "submission_pre_ftct.csv"
SAMPLE = REPO / "sample_submission.csv"
SUB_FTCT = REPO / "outputs" / "submission_ftct.csv"

METRICS_CSV = OUT / "ftct_metrics.csv"
PER_CLASS_CSV = OUT / "ftct_per_class.csv"
FOLD_CSV = OUT / "ftct_fold_metrics.csv"
PARAM_CSV = OUT / "ftct_params.csv"
BOOT_CSV = OUT / "ftct_bootstrap.csv"
AP_CSV = OUT / "ftct_score_ap.csv"
CONS_CSV = OUT / "ftct_consistency.csv"
LOG_PATH = OUT / "ftct_output.txt"

# --- fixed grids / shrinkage (mirrors Section 5) ---
GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
LAMBDA = 0.02
ROUNDS = 4
RESCUE_ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
FT_ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.5, 2.0)
CT_ALPHA_GRID = FT_ALPHA_GRID
TAU_GRID = (0.30, 0.50, 0.70, 0.90, 1.01)  # 1.01 == rule disabled (score never exceeds 1)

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
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    banner("FTCT — FT/CT late-fusion + pairwise consistency (SEED=20261210)")
    for f in (OOF, TEST, OVR, SHIP, EDGES):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    C = len(classes)
    labels = list(range(C))
    cls_idx = {c: i for i, c in enumerate(classes)}
    jft, jct = cls_idx["fuel_transfer"], cls_idx["catch_transshipment"]
    jres = cls_idx["rescue_assist"]

    oof = pd.read_parquet(OOF).set_index("ship_id")
    y = oof["y"].to_numpy().astype(int)
    folds = oof["fold"].to_numpy().astype(int)
    P = oof[[f"p_{c}" for c in classes]].to_numpy()
    base_pred = P.argmax(1)

    def macro_f1(y_true, pred):
        return float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0))

    base_f1 = macro_f1(y, base_pred)
    p(f"classes: {C}; train {len(y):,}; folds {sorted(set(folds.tolist()))}")
    p(f"base argmax OOF macro-F1 = {base_f1:.4f} (expected 0.3791)")

    # ---- pairwise edge scores aligned to OOF rows (predictions, NaN->0) ----
    ship = pd.read_parquet(SHIP).set_index("ship_id")
    ship_tr = ship.loc[ship["split"] == "train"].reindex(oof.index)
    assert ship_tr.index.is_unique and not ship_tr.index.isna().any()

    def score_vec(df, col):
        return np.nan_to_num(df[col].to_numpy(dtype=float), nan=0.0)

    sft = score_vec(ship_tr, "fuel_transfer_max")
    sct = score_vec(ship_tr, "catch_transshipment_max")

    # ---- rescue OVR score (adopted rare-class boost) ----
    ovr = pd.read_parquet(OVR)
    ovr_tr = ovr.loc[ovr["split"] == "train"].set_index("ship_id")
    s_rescue = ovr_tr.reindex(oof.index)["ovr_rescue_assist"].to_numpy(dtype=float)
    assert not np.isnan(s_rescue).any()

    # ---- FT/CT edge-score discriminative power (predictions vs TRAIN labels) ----
    ap_rows = []
    for cls, vec in (("fuel_transfer", sft), ("catch_transshipment", sct)):
        ytrue = (y == cls_idx[cls]).astype(int)
        mask = vec > 0
        apw = (
            float(average_precision_score(ytrue[mask], vec[mask]))
            if mask.sum() and ytrue[mask].sum() else float("nan")
        )
        ap_rows.append(dict(cls=cls, n_pos=int(ytrue.sum()), n_with_edges=int(mask.sum()),
                            ap_all=round(float(average_precision_score(ytrue, vec)), 4),
                            ap_within_edges=round(apw, 4),
                            mean=round(float(vec.mean()), 4), mx=round(float(vec.max()), 4)))
        p(f"  AP[{cls}] all={ap_rows[-1]['ap_all']:.4f} within_edges={apw:.4f} "
          f"(pos {ap_rows[-1]['n_pos']}, edges {ap_rows[-1]['n_with_edges']})")
    pd.DataFrame(ap_rows).to_csv(AP_CSV, index=False, lineterminator="\n")

    def make_obj(Pt, yt, sr, sft_t, sct_t):
        def obj(wv, ar_, af_, ac_):
            S = Pt * wv
            S[:, jres] = S[:, jres] + ar_ * sr
            if af_ != 0.0:
                S[:, jft] = S[:, jft] + af_ * sft_t
            if ac_ != 0.0:
                S[:, jct] = S[:, jct] + ac_ * sct_t
            return macro_f1(yt, S.argmax(1)) - LAMBDA * float(np.sum(np.log(wv) ** 2))
        return obj

    def fit_params(Pt, yt, sr, sft_t, sct_t, ft_grid, ct_grid):
        """Coordinate ascent over w, rescue alpha, FT alpha, CT alpha (fixed grids + shrinkage)."""
        w = np.ones(C)
        ar = af = ac = 0.0
        obj = make_obj(Pt, yt, sr, sft_t, sct_t)
        best = obj(w, ar, af, ac)
        for _ in range(ROUNDS):
            for c in range(C):
                cand = [(g, obj(np.where(np.arange(C) == c, g, w), ar, af, ac)) for g in GRID]
                g_best, s_best = max(cand, key=lambda t: t[1])
                w[c] = g_best
                best = max(best, s_best)
            for a in RESCUE_ALPHA_GRID:
                s = obj(w, a, af, ac)
                if s > best:
                    best, ar = s, a
            for a in ft_grid:
                s = obj(w, ar, a, ac)
                if s > best:
                    best, af = s, a
            for a in ct_grid:
                s = obj(w, ar, af, a)
                if s > best:
                    best, ac = s, a
        return w, ar, af, ac, best

    fold_ids = sorted(set(folds.tolist()))
    nF = len(fold_ids)

    # ---- adjacency + ship->score dicts for the label-free consistency rule ----
    edges = pd.read_parquet(EDGES)
    neigh: dict[str, list[str]] = {}
    for a, b in zip(edges["a_ship"].to_numpy(), edges["b_ship"].to_numpy()):
        neigh.setdefault(a, []).append(b)
        neigh.setdefault(b, []).append(a)
    ft_by_ship = ship["fuel_transfer_max"].fillna(0.0).to_dict()
    ct_by_ship = ship["catch_transshipment_max"].fillna(0.0).to_dict()

    def apply_consistency(pred, ship_ids, tau_ft, tau_ct):
        """Label-free rule: enforce FT (then CT) on ships whose high-confidence edge has BOTH
        endpoints confident (score >= tau), using predicted edge scores only."""
        out = pred.copy()
        if tau_ft > 1.0 and tau_ct > 1.0:
            return out
        for i, sid in enumerate(ship_ids):
            nf = neigh.get(sid, ())
            if tau_ft <= 1.0 and ft_by_ship.get(sid, 0.0) >= tau_ft and \
                    any(ft_by_ship.get(n, 0.0) >= tau_ft for n in nf):
                if out[i] != jft:
                    out[i] = jft
            if tau_ct <= 1.0 and ct_by_ship.get(sid, 0.0) >= tau_ct and \
                    any(ct_by_ship.get(n, 0.0) >= tau_ct for n in nf):
                if out[i] != jft and out[i] != jct:
                    out[i] = jct
        return out

    # ================= nested fits: Section 5 vs FTCT =================
    pred_s5 = np.zeros_like(base_pred)
    pred_ftct = np.zeros_like(base_pred)
    W5 = np.zeros((nF, C)); AR5 = np.zeros(nF)
    WF = np.zeros((nF, C)); ARF = np.zeros(nF); AFT = np.zeros(nF); ACT = np.zeros(nF)

    for idx, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        # Section 5 (no FT/CT boost): FT/CT grids collapsed to {0}
        w5, ar5, _, _, _ = fit_params(P[pool], y[pool], s_rescue[pool], sft[pool], sct[pool],
                                      [0.0], [0.0])
        W5[idx] = w5; AR5[idx] = ar5
        S5 = P[va] * w5
        S5[:, jres] += ar5 * s_rescue[va]
        pred_s5[va] = S5.argmax(1)
        # FTCT boost
        wf, arf, af, ac, _ = fit_params(P[pool], y[pool], s_rescue[pool], sft[pool], sct[pool],
                                        FT_ALPHA_GRID, CT_ALPHA_GRID)
        WF[idx] = wf; ARF[idx] = arf; AFT[idx] = af; ACT[idx] = ac
        SF = P[va] * wf
        SF[:, jres] += arf * s_rescue[va]
        SF[:, jft] += af * sft[va]
        SF[:, jct] += ac * sct[va]
        pred_ftct[va] = SF.argmax(1)
        p(f"  fold {k}: base={macro_f1(y[va], base_pred[va]):.4f} "
          f"s5={macro_f1(y[va], pred_s5[va]):.4f} ftct={macro_f1(y[va], pred_ftct[va]):.4f} "
          f"ar={arf:.2f} aft={af:.2f} act={ac:.2f}")

    s5_f1 = macro_f1(y, pred_s5)
    ftct_f1 = macro_f1(y, pred_ftct)
    p(f"nested OOF: base={base_f1:.4f}  section5={s5_f1:.4f} (reproduce 0.3844)  "
      f"ftct={ftct_f1:.4f} (delta vs s5 {ftct_f1 - s5_f1:+.4f})")

    # ---- median test rule parameters ----
    w_med5 = np.median(W5, axis=0); ar_med5 = float(np.median(AR5))
    w_medf = np.median(WF, axis=0); ar_medf = float(np.median(ARF))
    af_med = float(np.median(AFT)); ac_med = float(np.median(ACT))
    p("ftct params per fold: aft=" + str(np.round(AFT, 2).tolist()) +
      " act=" + str(np.round(ACT, 2).tolist()) + " ar=" + str(np.round(ARF, 2).tolist()))
    p(f"ftct medians: aft={af_med:.2f} act={ac_med:.2f} rescue={ar_medf:.2f}")

    # ---- pairwise consistency, nested-tuned thresholds on top of the FTCT preds ----
    pred_cons = pred_ftct.copy()
    TAUFT = np.zeros(nF); TAUCT = np.zeros(nF)
    for idx, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        # tune tau on the pool by coordinate scan (labels used only to SCORE the rule)
        best_t = (macro_f1(y[pool], pred_ftct[pool]), 1.01, 1.01)
        for tf in TAU_GRID:
            for tc in TAU_GRID:
                if tf > 1.0 and tc > 1.0:
                    cand = pred_ftct[pool]
                else:
                    cand = apply_consistency(pred_ftct[pool], oof.index[pool].to_numpy(), tf, tc)
                m = macro_f1(y[pool], cand)
                if m > best_t[0]:
                    best_t = (m, tf, tc)
        TAUFT[idx], TAUCT[idx] = best_t[1], best_t[2]
        if best_t[1] > 1.0 and best_t[2] > 1.0:
            pred_cons[va] = pred_ftct[va]
        else:
            pred_cons[va] = apply_consistency(pred_ftct[va], oof.index[va].to_numpy(),
                                              best_t[1], best_t[2])
    cons_f1 = macro_f1(y, pred_cons)
    p(f"nested consistency on FTCT: {cons_f1:.4f} (delta vs ftct {cons_f1 - ftct_f1:+.4f}); "
      f"per-fold tau_ft={TAUFT.tolist()} tau_ct={TAUCT.tolist()}")

    # ---- paired bootstrap: ftct vs section5, and consistency vs ftct ----
    rng = np.random.default_rng(SEED)
    n = len(y)
    idx_all = np.arange(n)
    d_ftct, d_cons = [], []
    for _ in range(1000):
        bi = rng.integers(0, n, size=n)
        d_ftct.append(macro_f1(y[bi], pred_ftct[bi]) - macro_f1(y[bi], pred_s5[bi]))
        d_cons.append(macro_f1(y[bi], pred_cons[bi]) - macro_f1(y[bi], pred_ftct[bi]))
    d_ftct = np.asarray(d_ftct); d_cons = np.asarray(d_cons)

    def ci(a):
        lo, hi = np.percentile(a, [2.5, 97.5])
        return round(float(a.mean()), 5), round(float(lo), 5), round(float(hi), 5), \
            round(float((a > 0).mean()), 3)

    mf, lof, hif, pf = ci(d_ftct)
    mc, loc, hic, pc = ci(d_cons)
    p(f"bootstrap FTCT vs S5 : mean={mf:+.5f} CI95=[{lof:+.5f},{hif:+.5f}] P(>0)={pf}")
    p(f"bootstrap CONS vs FTCT: mean={mc:+.5f} CI95=[{loc:+.5f},{hic:+.5f}] P(>0)={pc}")
    pd.DataFrame([
        dict(comparison="ftct_minus_section5", mean=mf, ci_lo=lof, ci_hi=hif, p_positive=pf,
             excludes_zero=bool(lof > 0 or hif < 0)),
        dict(comparison="consistency_minus_ftct", mean=mc, ci_lo=loc, ci_hi=hic, p_positive=pc,
             excludes_zero=bool(loc > 0 or hic < 0)),
    ]).to_csv(BOOT_CSV, index=False, lineterminator="\n")

    # ---- per-class deltas ----
    def per_class(pred):
        _, _, f, sup = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
        return f, sup

    f_b, sup = per_class(base_pred)
    f_s5, _ = per_class(pred_s5)
    f_ft, _ = per_class(pred_ftct)
    f_co, _ = per_class(pred_cons)
    per_class_df = pd.DataFrame(dict(
        cls=classes, n=sup.astype(int),
        base_f1=np.round(f_b, 4), s5_f1=np.round(f_s5, 4), ftct_f1=np.round(f_ft, 4),
        cons_f1=np.round(f_co, 4),
        ftct_delta_vs_s5=np.round(f_ft - f_s5, 4)))
    per_class_df.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")

    fold_rows = []
    for idx, k in enumerate(fold_ids):
        va = folds == k
        fold_rows.append(dict(fold=int(k), n=int(va.sum()),
                              base=round(macro_f1(y[va], base_pred[va]), 4),
                              s5=round(macro_f1(y[va], pred_s5[va]), 4),
                              ftct=round(macro_f1(y[va], pred_ftct[va]), 4),
                              cons=round(macro_f1(y[va], pred_cons[va]), 4)))
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")

    ft_ft, ct_ft = f_ft[jft], f_ft[jct]
    ft_s5, ct_s5 = f_s5[jft], f_s5[jct]
    ft_delta, ct_delta = ft_ft - ft_s5, ct_ft - ct_s5

    # ---- adoption decision ----
    macro_improves = ftct_f1 > s5_f1
    ci_excludes0 = bool(lof > 0 or hif < 0)
    ftct_adopt = macro_improves and ci_excludes0
    # targeted: FT or CT F1 up materially (>= 0.02) AND not degrading the other by >= 0.02
    targeted = (ft_delta >= 0.02 or ct_delta >= 0.02) and (ft_delta >= -0.02 and ct_delta >= -0.02)
    adopt_boost = ftct_adopt or targeted

    cons_adopt = (cons_f1 > ftct_f1) and (loc > 0 or hic < 0)
    p("")
    p(f"decision: macro FTCT {ftct_f1:.4f} vs S5 {s5_f1:.4f} (improves={macro_improves}, "
      f"CI_excludes0={ci_excludes0}); FT F1 {ft_s5:.4f}->{ft_ft:.4f} (d{ft_delta:+.4f}); "
      f"CT F1 {ct_s5:.4f}->{ct_ft:.4f} (d{ct_delta:+.4f}); targeted={targeted}")
    p(f"adopt boost = {adopt_boost}; adopt consistency = {cons_adopt}")

    adopted_pred_oof = pred_ftct if adopt_boost else pred_s5
    adopted_pred_oof = pred_cons if (adopt_boost and cons_adopt) else adopted_pred_oof
    adopted_f1 = macro_f1(y, adopted_pred_oof)

    # ---- metrics tables ----
    metrics = pd.DataFrame([
        dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="section5_nested_tuned", oof_macro_f1=round(s5_f1, 4)),
        dict(model="ftct_nested_tuned", oof_macro_f1=round(ftct_f1, 4)),
        dict(model="ftct_nested_plus_consistency", oof_macro_f1=round(cons_f1, 4)),
        dict(model="adopted_oof", oof_macro_f1=round(adopted_f1, 4)),
        dict(model="delta_ftct_vs_s5", oof_macro_f1=round(ftct_f1 - s5_f1, 5)),
        dict(model="delta_cons_vs_ftct", oof_macro_f1=round(cons_f1 - ftct_f1, 5)),
    ])
    metrics.to_csv(METRICS_CSV, index=False, lineterminator="\n")

    param_rows = []
    for idx, k in enumerate(fold_ids):
        row = dict(fold=int(k))
        row.update({c: round(WF[idx, j], 4) for j, c in enumerate(classes)})
        row.update(rescue_alpha=round(ARF[idx], 3), ft_alpha=round(AFT[idx], 3),
                   ct_alpha=round(ACT[idx], 3), tau_ft=TAUFT[idx], tau_ct=TAUCT[idx])
        param_rows.append(row)
    med = dict(fold="median")
    med.update({c: round(w_medf[j], 4) for j, c in enumerate(classes)})
    med.update(rescue_alpha=round(ar_medf, 3), ft_alpha=round(af_med, 3), ct_alpha=round(ac_med, 3),
               tau_ft=float(np.median(TAUFT)), tau_ct=float(np.median(TAUCT)))
    param_rows.append(med)
    pd.DataFrame(param_rows).to_csv(PARAM_CSV, index=False, lineterminator="\n")

    pd.DataFrame([dict(rule="two_endpoint_pairwise_consistency_from_predicted_scores",
                       tau_ft_per_fold="|".join(str(t) for t in TAUFT),
                       tau_ct_per_fold="|".join(str(t) for t in TAUCT),
                       nested_prev=round(ftct_f1, 4), nested_after=round(cons_f1, 4),
                       delta=round(cons_f1 - ftct_f1, 5), adopted=bool(cons_adopt))
                  ]).to_csv(CONS_CSV, index=False, lineterminator="\n")

    p("")
    p("per-class F1 (base | s5 | ftct | cons):")
    for r in per_class_df.itertuples(index=False):
        star = " *" if r.cls in ("fuel_transfer", "catch_transshipment") else ""
        p(f"  {r.cls:22s} n={r.n:4d} {r.base_f1:.4f} | {r.s5_f1:.4f} | {r.ftct_f1:.4f} | "
          f"{r.cons_f1:.4f}{star}")

    # ---- submission (only if adopted) ----
    changed = False
    if adopt_boost:
        te = pd.read_parquet(TEST).set_index("ship_id")
        Pt = te[[f"p_{c}" for c in classes]].to_numpy()
        ovr_all = ovr.set_index("ship_id")
        s_res_te = ovr_all.reindex(te.index)["ovr_rescue_assist"].to_numpy(dtype=float)
        assert not np.isnan(s_res_te).any()
        ship_te = ship.reindex(te.index)
        sft_te = np.nan_to_num(ship_te["fuel_transfer_max"].to_numpy(dtype=float), nan=0.0)
        sct_te = np.nan_to_num(ship_te["catch_transshipment_max"].to_numpy(dtype=float), nan=0.0)
        S = Pt * w_medf
        S[:, jres] += ar_medf * s_res_te
        S[:, jft] += af_med * sft_te
        S[:, jct] += ac_med * sct_te
        pred_te = S.argmax(1)
        if cons_adopt:
            tf_med = float(np.median(TAUFT)); tc_med = float(np.median(TAUCT))
            pred_te = apply_consistency(pred_te, te.index.to_numpy(), tf_med, tc_med)
        pred_labels = [classes[i] for i in pred_te]

        # always write the FTCT variant for the record; only promote to submission.csv if adopted
        sample = pd.read_csv(SAMPLE)
        written = pd.DataFrame(
            {"id": sample["id"],
             "label": pd.Series(pred_labels, index=te.index).reindex(sample["id"]).to_numpy()})
        assert len(written) == 15000 and written["id"].is_unique
        assert set(written["id"]) == set(sample["id"])
        assert written["label"].isin(classes).all() and not written["label"].isna().any()
        written.to_csv(SUB_FTCT, index=False, lineterminator="\n")
        p(f"wrote candidate {SUB_FTCT.relative_to(REPO)}: {written.shape}")

        if SUB.exists() and not SUB_PRE.exists():
            shutil.copyfile(SUB, SUB_PRE)
            p(f"backup: {SUB.relative_to(REPO)} -> {SUB_PRE.relative_to(REPO)}")
        written.to_csv(SUB, index=False, lineterminator="\n")
        changed = True
        p(f"promoted to {SUB.relative_to(REPO)}; label counts "
          f"{written['label'].value_counts().to_dict()}")
    else:
        p("NOT adopted — outputs/submission.csv left unchanged.")

    p("")
    p(f"tracked: {METRICS_CSV.name}, {PER_CLASS_CSV.name}, {FOLD_CSV.name}, {PARAM_CSV.name}, "
      f"{BOOT_CSV.name}, {AP_CSV.name}, {CONS_CSV.name}")
    p(f"submission changed = {changed}")
    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
