#!/usr/bin/env python
"""RESCUE-FUSION (FINAL-PUSH Stage A) — surgical rescue_assist fusion of seqp + OVR + base.

LABEL DISCIPLINE (W-FP-1): train_labels.csv is read only as the supervised target / evaluation
reference for TRAIN ships. seqp and OVR scores are MODEL PREDICTIONS, never labels. No
test/unlabelled labels, no sample_submission labels, no leaderboard, no external data. No data
file is modified. outputs/submission.csv is NEVER overwritten; a candidate
outputs/submission_rescue_fusion.csv is written only if a bootstrap CI excludes 0.

Idea: keep EVERY class from the live Section 5 base (ensemble_add_weighted * per-class
multipliers) except rescue_assist. For rescue only, fuse the base rescue probability with the
pretrained-seqp rescue probability (convex beta blend) and add the OVR rescue score (alpha boost),
with per-fold beta/alpha fitted on folds != k (nested; inner fits only, no full-OOF selection),
bounded grids so rescue cannot explode. Apply the Section 5 elementwise-median multipliers to the
non-rescue classes unchanged.

Run (repo root): uv run work/scripts/rescue_fusion.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, f1_score,
                             precision_recall_fscore_support)

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
SEQ_DIR = Path(__import__("os").environ.get(
    "SEQP_SEQ_DIR", REPO / "work" / "kaggle" / "seq-pretrain-out"))
SEED = 20261210
N_BOOT = 1000
BETA_GRID = np.round(np.arange(0.0, 0.7001, 0.1), 2)   # cap: rescue prob blend <= 0.7
ALPHA_GRID = (0.0, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5)  # OVR boost cap 0.5
LAMBDA = 0.02

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
SEQ_OOF = SEQ_DIR / "seqp_oof_probs.parquet"
SEQ_TEST = SEQ_DIR / "seqp_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission_rescue_fusion.csv"

METRICS_CSV = OUT / "rescue_fusion_metrics.csv"
PER_CLASS_CSV = OUT / "rescue_fusion_per_class.csv"
FOLD_CSV = OUT / "rescue_fusion_fold_metrics.csv"
BOOT_CSV = OUT / "rescue_fusion_bootstrap.csv"
PARAMS_CSV = OUT / "rescue_fusion_params.csv"
LOG_PATH = OUT / "rescue_fusion_output.txt"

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


def main() -> int:
    banner("RESCUE-FUSION — surgical rescue_assist fusion (SEED=20261210)")
    for f in (BASE_OOF, BASE_TEST, SEQ_OOF, SEQ_TEST, MULT, OVR):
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
    j = classes.index("rescue_assist")

    base = pd.read_parquet(BASE_OOF).set_index("ship_id")
    y = base["y"].to_numpy().astype(int)
    folds = base["fold"].to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    Pb = base[[f"p_{c}" for c in classes]].to_numpy()

    seq = pd.read_parquet(SEQ_OOF).set_index("ship_id").reindex(base.index)
    assert not seq[[f"p_{c}" for c in classes]].isna().any().any(), "seqp OOF alignment failed"
    Ps = seq[[f"p_{c}" for c in classes]].to_numpy()

    ovr = pd.read_parquet(OVR).set_index("ship_id")
    o_res = ovr.loc[base.index, "ovr_rescue_assist"].to_numpy(float)

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    def rescue_f1(pred, yy=y):
        return float(f1_score(yy, pred, labels=[j], average="macro", zero_division=0))

    # ---- Section 5 baseline score matrix (reconstructed from per-fold multipliers) -> 0.3844
    mult = pd.read_csv(MULT)
    P_s5 = np.zeros_like(Pb)
    for _, row in mult[mult["fold"].astype(str).str.isdigit()].iterrows():
        k = int(row["fold"])
        wv = np.array([float(row[c]) for c in classes])
        a = float(row["rescue_alpha"])
        m = folds == k
        S = Pb[m] * wv[None, :]
        S[:, j] += a * o_res[m]
        P_s5[m] = S
    s5_f1 = macro(P_s5.argmax(1))
    base_f1 = macro(Pb.argmax(1))
    p(f"base argmax OOF={base_f1:.4f}; Section5 reconstructed OOF={s5_f1:.4f} (expect 0.3844)")
    p(f"rescue-only: base F1={rescue_f1(Pb.argmax(1)):.4f} s5 F1={rescue_f1(P_s5.argmax(1)):.4f} "
      f"AP(base)={average_precision_score((y == j).astype(int), Pb[:, j]):.4f} "
      f"AP(seqp)={average_precision_score((y == j).astype(int), Ps[:, j]):.4f}")

    med = mult.loc[mult["fold"] == "median"].iloc[0]
    wc = np.array([float(med[c]) for c in classes])

    # ---- nested surgical fusion: fit (beta, alpha) on folds != k, apply to fold k
    banner("1. nested rescue-only fusion (beta on base/seqp rescue prob, alpha OVR boost)")
    P_fus = np.zeros_like(Pb)
    params = []
    for k in fold_ids:
        pool = folds != k
        va = folds == k
        yp = y[pool]
        # fixed non-rescue score matrix on the pool (Section5 multipliers, rescue col overwritten)
        S_pool = Pb[pool] * wc[None, :]
        base_res = Pb[pool, j] * wc[j]
        sa_pool = Ps[pool, j]
        ov_pool = o_res[pool]
        best = None
        for beta in BETA_GRID:
            pf = (1.0 - beta) * Pb[pool, j] + beta * sa_pool
            for alpha in ALPHA_GRID:
                S = S_pool.copy()
                S[:, j] = pf * wc[j] + alpha * ov_pool
                s = macro(S.argmax(1), yp) - LAMBDA * float(beta ** 2 + alpha ** 2)
                if best is None or s > best[0]:
                    best = (s, float(beta), float(alpha))
        _, beta, alpha = best
        S = Pb[va] * wc[None, :]
        pf = (1.0 - beta) * Pb[va, j] + beta * Ps[va, j]
        S[:, j] = pf * wc[j] + alpha * o_res[va]
        P_fus[va] = S
        params.append(dict(fold=int(k), beta=beta, alpha=alpha))
        p(f"  fold {k}: beta={beta} alpha={alpha} "
          f"rescueF1={rescue_f1(S.argmax(1), y[va]):.4f} "
          f"macro={macro(S.argmax(1), y[va]):.4f}")
    fus_f1 = macro(P_fus.argmax(1))
    fus_rescue_f1 = rescue_f1(P_fus.argmax(1))
    s5_rescue_f1 = rescue_f1(P_s5.argmax(1))
    p(f"fused nested OOF={fus_f1:.4f} (Section5 {s5_f1:.4f}); "
      f"rescue F1 {s5_rescue_f1:.4f} -> {fus_rescue_f1:.4f}")

    # ---- bootstrap vs Section 5
    rng = np.random.default_rng(SEED)
    dfus = np.empty(N_BOOT)
    pres_fus = P_fus.argmax(1)
    pres_s5 = P_s5.argmax(1)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        dfus[i] = macro(pres_fus[idx], y[idx]) - macro(pres_s5[idx], y[idx])
    b = dict(comparison="rescue_fusion_vs_section5", delta=round(fus_f1 - s5_f1, 5),
             lo=round(float(np.quantile(dfus, 0.025)), 5),
             hi=round(float(np.quantile(dfus, 0.975)), 5),
             p_gt0=round(float((dfus > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)
    p(f"bootstrap vs Section5: delta={b['delta']:+.5f} "
      f"CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt0']}")
    adopted = bool(fus_f1 > s5_f1 and b["lo"] > 0)
    p(f"adopted={adopted}")

    # ---- per-class
    _, _, f1_b, sup = precision_recall_fscore_support(y, Pb.argmax(1), labels=labels,
                                                      zero_division=0)
    _, _, f1_s5, _ = precision_recall_fscore_support(y, P_s5.argmax(1), labels=labels,
                                                     zero_division=0)
    _, _, f1_fus, _ = precision_recall_fscore_support(y, P_fus.argmax(1), labels=labels,
                                                      zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_f1=np.round(f1_b, 4), s5_f1=np.round(f1_s5, 4),
                                  fused_f1=np.round(f1_fus, 4)))
    per_class["delta_vs_s5"] = np.round(f1_fus - f1_s5, 4)

    # ---- candidate submission
    if adopted:
        banner("2. adopted -> candidate outputs/submission_rescue_fusion.csv (submission safe)")
        te = pd.read_parquet(BASE_TEST).set_index("ship_id")
        st = pd.read_parquet(SEQ_TEST).set_index("ship_id").reindex(te.index)
        assert len(te) == 15000 and not st[[f"p_{c}" for c in classes]].isna().any().any()
        Qb = te[[f"p_{c}" for c in classes]].to_numpy()
        Qs = st[[f"p_{c}" for c in classes]].to_numpy()
        ovr_te = ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        med_beta = float(np.median([r["beta"] for r in params]))
        med_alpha = float(np.median([r["alpha"] for r in params]))
        S = Qb * wc[None, :]
        pf = (1.0 - med_beta) * Qb[:, j] + med_beta * Qs[:, j]
        S[:, j] = pf * wc[j] + med_alpha * ovr_te
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te.index.to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)} (beta={med_beta} alpha={med_alpha}); "
          f"rescue count={int((sub['label'] == 'rescue_assist').sum())}")
    else:
        p("not adopted -> no candidate submission written")

    # ---- artifacts
    pd.DataFrame([dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
                  dict(model="section5_nested_tuned", oof_macro_f1=round(s5_f1, 4)),
                  dict(model="rescue_fusion_nested", oof_macro_f1=round(fus_f1, 4)),
                  dict(model="adopted", oof_macro_f1=float(adopted))]).to_csv(
        METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fold_rows = [dict(fold=r["fold"], beta=r["beta"], alpha=r["alpha"],
                      s5=round(macro(P_s5[folds == r["fold"]].argmax(1), y[folds == r["fold"]]), 4),
                      fused=round(macro(P_fus[folds == r["fold"]].argmax(1), y[folds == r["fold"]]), 4))
                 for r in params]
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame([b]).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(params + [dict(fold="median",
                                beta=float(np.median([r["beta"] for r in params])),
                                alpha=float(np.median([r["alpha"] for r in params])))]
                 ).to_csv(PARAMS_CSV, index=False, lineterminator="\n")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
