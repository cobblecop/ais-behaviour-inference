#!/usr/bin/env python
"""SEQ-S5 — sequence-augmented Section 5: per-class nested blend + full multiplier retune.

LABEL DISCIPLINE (W-SEQ5-1): train_labels.csv is read only as the supervised target/evaluation
reference for TRAIN ships. Sequence probabilities are model predictions (label-free inputs).
No test/unlabelled labels, no sample_submission labels, no leaderboard, no external data.
No data file is modified. outputs/submission.csv is NEVER overwritten; a candidate
outputs/submission_seq_s5.csv is written only if the augmented scheme is CI-better.

Protocol (E2 nested):
  outer = C1 folds. For outer fold k, coordinate ascent on folds != k fits, per class c:
    blend beta_c  in [0,1] (grid 0.1),  multiplier w_c in [0.4, 2.5] (grid, log-L2 shrink),
    rescue alpha  in {0,.1,...,.6},
  with score_c = w_c * ((1-beta_c)*P_base_c + beta_c*P_seq_c); score_rescue += alpha*ovr_rescue.
  Fold k is scored only with the fold-k-fitted parameters -> augmented Section 5 OOF.
  The test rule uses the elementwise median of the per-fold parameters.

Run (repo root): uv run work/scripts/seq_s5.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
SEQ_DIR = REPO / "work" / "kaggle" / "seq-out"
SEED = 20261210
N_BOOT = 1000
GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
BETA_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)
ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
LAMBDA = 0.02
ROUNDS = 4

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
SEQ_OOF = SEQ_DIR / "seq_oof_probs.parquet"
SEQ_TEST = SEQ_DIR / "seq_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission_seq_s5.csv"

METRICS_CSV = OUT / "seq_s5_metrics.csv"
PER_CLASS_CSV = OUT / "seq_s5_per_class.csv"
FOLD_CSV = OUT / "seq_s5_fold_metrics.csv"
BOOT_CSV = OUT / "seq_s5_bootstrap.csv"
PARAMS_CSV = OUT / "seq_s5_params.csv"
CLASS_BOOT_CSV = OUT / "seq_s5_class_bootstrap.csv"
LOG_PATH = OUT / "seq_s5_output.txt"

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
    banner("SEQ-S5 — sequence-augmented Section 5 (SEED=20261210, RNG-free)")
    for f in (BASE_OOF, BASE_TEST, SEQ_OOF, SEQ_TEST, MULT, OVR):
        if not f.exists():
            p(f"MISSING input: {f}")
            return 2
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    C = len(classes)
    labels = list(range(C))
    cls_idx = {c: i for i, c in enumerate(classes)}

    base = pd.read_parquet(BASE_OOF).set_index("ship_id")
    y = base["y"].to_numpy().astype(int)
    folds = base["fold"].to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    Pb = base[[f"p_{c}" for c in classes]].to_numpy()

    seq = pd.read_parquet(SEQ_OOF).set_index("ship_id").reindex(base.index)
    assert not seq[[f"p_{c}" for c in classes]].isna().any().any()
    Ps = seq[[f"p_{c}" for c in classes]].to_numpy()

    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[base.index, "ovr_rescue_assist"].to_numpy(float)
    j_rescue = cls_idx["rescue_assist"]

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    # Section 5 baseline OOF (per-fold median-rule multipliers reconstructed from its parameters)
    mult = pd.read_csv(MULT)
    P_s5 = np.zeros_like(Pb)
    for _, row in mult[mult["fold"].astype(str).str.isdigit()].iterrows():
        k = int(row["fold"])
        wv = np.array([float(row[c]) for c in classes])
        a = float(row["rescue_alpha"])
        m = folds == k
        S = Pb[m] * wv[None, :]
        S[:, j_rescue] += a * s_rescue[m]
        P_s5[m] = S
    s5_f1 = macro(P_s5.argmax(1))
    base_f1 = macro(Pb.argmax(1))
    p(f"base argmax OOF={base_f1:.4f}; Section5 reconstructed OOF={s5_f1:.4f} (expect 0.3844)")

    # ---------------------------------------------------------------- nested joint fit
    banner("1. nested per-class blend beta_c + multiplier w_c + rescue alpha (folds != k)")
    params_by_fold = []
    P_aug = np.zeros_like(Pb)
    P_sel = np.zeros_like(Pb)
    sel_rescue = []  # (fold, beta_rescue, w_rescue)
    for k in fold_ids:
        pool = folds != k
        va = folds == k
        beta = np.zeros(C)
        w = np.ones(C)
        alpha = 0.0

        def score_of(beta_v, w_v, a_v, rows):
            B = (1.0 - beta_v[None, :]) * Pb[rows] + beta_v[None, :] * Ps[rows]
            S = B * w_v[None, :]
            S[:, j_rescue] += a_v * s_rescue[rows]
            return macro(S.argmax(1), y[rows]) - LAMBDA * float(np.sum(np.log(w_v) ** 2))

        best = score_of(beta, w, alpha, pool)
        for _ in range(ROUNDS):
            for c in range(C):
                cand = [(b, score_of(np.where(np.arange(C) == c, b, beta), w, alpha, pool))
                        for b in BETA_GRID]
                beta[c] = max(cand, key=lambda t: t[1])[0]
                best = max(best, max(cand, key=lambda t: t[1])[1])
            for c in range(C):
                cand = [(g, score_of(beta, np.where(np.arange(C) == c, g, w), alpha, pool))
                        for g in GRID]
                w[c] = max(cand, key=lambda t: t[1])[0]
                best = max(best, max(cand, key=lambda t: t[1])[1])
            for a in ALPHA_GRID:
                s = score_of(beta, w, a, pool)
                if s > best:
                    best, alpha = s, float(a)
        # apply to held-out fold
        B = (1.0 - beta[None, :]) * Pb[va] + beta[None, :] * Ps[va]
        S = B * w[None, :]
        S[:, j_rescue] += alpha * s_rescue[va]
        P_aug[va] = S
        # selective variant: keep the Section 5 score matrix, replace ONLY the rescue column
        # with the sequence-blended rescue score (captures the CI-supported rescue gain without
        # the drifting_breakdown / at_anchor losses).
        Ssel = P_s5[va].copy()
        rescue_blend = ((1.0 - beta[j_rescue]) * Pb[va][:, j_rescue]
                        + beta[j_rescue] * Ps[va][:, j_rescue]) * w[j_rescue]
        Ssel[:, j_rescue] = rescue_blend
        P_sel[va] = Ssel
        sel_rescue.append((int(k), float(beta[j_rescue]), float(w[j_rescue])))
        params_by_fold.append(dict(fold=int(k), alpha=alpha,
                                  beta=";".join(f"{c}={beta[i]:.2f}" for i, c in enumerate(classes)),
                                  w=";".join(f"{c}={w[i]:.2f}" for i, c in enumerate(classes)),
                                  pool_obj=round(best, 5)))
        p(f"  fold {k}: alpha={alpha} mean_beta={beta.mean():.3f} "
          f"n_beta_pos={int((beta > 0).sum())} mean_w={w.mean():.3f}")

    aug_f1 = macro(P_aug.argmax(1))
    sel_f1 = macro(P_sel.argmax(1))
    p(f"sequence-augmented Section5 nested OOF = {aug_f1:.4f} "
      f"(Section5 {s5_f1:.4f}, base {base_f1:.4f}, delta {aug_f1 - s5_f1:+.4f})")
    p(f"selective (rescue-only blend) nested OOF = {sel_f1:.4f} "
      f"(delta vs Section5 {sel_f1 - s5_f1:+.4f})")

    # ---------------------------------------------------------------- bootstrap + per-class
    rng = np.random.default_rng(SEED)
    ds = np.empty(N_BOOT)
    dsel = np.empty(N_BOOT)
    pa, pb_ = P_aug.argmax(1), P_s5.argmax(1)
    psel = P_sel.argmax(1)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        ds[i] = macro(pa[idx], y[idx]) - macro(pb_[idx], y[idx])
        dsel[i] = macro(psel[idx], y[idx]) - macro(pb_[idx], y[idx])
    boot = dict(comparison="seq_s5_vs_section5", delta=round(aug_f1 - s5_f1, 5),
                lo=round(float(np.quantile(ds, 0.025)), 5),
                hi=round(float(np.quantile(ds, 0.975)), 5),
                p_gt0=round(float((ds > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)
    boot_sel = dict(comparison="seq_s5_selective_vs_section5", delta=round(sel_f1 - s5_f1, 5),
                    lo=round(float(np.quantile(dsel, 0.025)), 5),
                    hi=round(float(np.quantile(dsel, 0.975)), 5),
                    p_gt0=round(float((dsel > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)
    p(f"bootstrap vs Section5: delta={boot['delta']:+.5f} "
      f"CI=[{boot['lo']:+.5f},{boot['hi']:+.5f}] p>0={boot['p_gt0']}")
    p(f"selective vs Section5: delta={boot_sel['delta']:+.5f} "
      f"CI=[{boot_sel['lo']:+.5f},{boot_sel['hi']:+.5f}] p>0={boot_sel['p_gt0']}")
    adopted_overall = bool(aug_f1 > s5_f1 and boot["lo"] > 0)
    adopted = bool(adopted_overall or (sel_f1 > s5_f1 and boot_sel["lo"] > 0))
    p(f"adopted_overall={adopted_overall} adopted_selective_or_overall={adopted}")

    _, _, f1_b, sup = precision_recall_fscore_support(y, Pb.argmax(1), labels=labels,
                                                      zero_division=0)
    _, _, f1_s5, _ = precision_recall_fscore_support(y, P_s5.argmax(1), labels=labels,
                                                     zero_division=0)
    _, _, f1_aug, _ = precision_recall_fscore_support(y, P_aug.argmax(1), labels=labels,
                                                      zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_f1=np.round(f1_b, 4), s5_f1=np.round(f1_s5, 4),
                                  seq_s5_f1=np.round(f1_aug, 4)))
    per_class["delta_vs_s5"] = np.round(f1_aug - f1_s5, 4)

    # ---------------------------------------------------------------- candidate submission
    if adopted:
        banner("2. adopted -> candidate outputs/submission_seq_s5.csv (submission.csv safe)")
        te = pd.read_parquet(BASE_TEST).set_index("ship_id")
        st = pd.read_parquet(SEQ_TEST).set_index("ship_id").reindex(te.index)
        assert not st[[f"p_{c}" for c in classes]].isna().any().any()
        Qb = te[[f"p_{c}" for c in classes]].to_numpy()
        Qs = st[[f"p_{c}" for c in classes]].to_numpy()
        med = mult.loc[mult["fold"] == "median"].iloc[0]
        wc = np.array([float(med[c]) for c in classes])
        alpha = float(med["rescue_alpha"])
        S = Qb * wc[None, :]
        S[:, j_rescue] += alpha * ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        br = float(np.median([s[1] for s in sel_rescue]))
        wr = float(np.median([s[2] for s in sel_rescue]))
        S[:, j_rescue] = ((1.0 - br) * Qb[:, j_rescue] + br * Qs[:, j_rescue]) * wr
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te.index.to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)} (selective rescue rule: beta={br} w={wr}, "
          f"alpha={alpha}); distribution {sub['label'].value_counts().to_dict()}")
    else:
        p("not adopted -> no candidate submission written")

    # ---------------------------------------------------------------- artifacts
    pd.DataFrame([dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
                  dict(model="section5_nested_tuned", oof_macro_f1=round(s5_f1, 4)),
                  dict(model="seq_s5_augmented_nested", oof_macro_f1=round(aug_f1, 4)),
                  dict(model="seq_s5_selective_nested", oof_macro_f1=round(sel_f1, 4)),
                  dict(model="adopted", oof_macro_f1=float(adopted))]).to_csv(
        METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fold_rows = []
    for r in params_by_fold:
        m = folds == int(r["fold"])
        fold_rows.append(dict(fold=r["fold"], alpha=r["alpha"],
                              s5=round(macro(P_s5[m].argmax(1), y[m]), 4),
                              seq_s5=round(macro(P_aug[m].argmax(1), y[m]), 4),
                              seq_s5_selective=round(macro(P_sel[m].argmax(1), y[m]), 4)))
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame([boot, boot_sel]).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    # per-class bootstrap CIs for the classes that move materially (|delta| >= 0.02)
    movers = [i for i in range(C) if abs(f1_aug[i] - f1_s5[i]) >= 0.02]
    crows = []
    rngc = np.random.default_rng(SEED)
    for i in movers:
        dc = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rngc.integers(0, len(y), len(y))
            dc[b] = (f1_score(y[idx], pa[idx], labels=[i], average="macro", zero_division=0)
                     - f1_score(y[idx], pb_[idx], labels=[i], average="macro", zero_division=0))
        crows.append(dict(cls=classes[i], n=int(sup[i]),
                          s5_f1=round(float(f1_s5[i]), 4), seq_s5_f1=round(float(f1_aug[i]), 4),
                          delta=round(float(f1_aug[i] - f1_s5[i]), 4),
                          lo=round(float(np.quantile(dc, 0.025)), 4),
                          hi=round(float(np.quantile(dc, 0.975)), 4),
                          p_gt0=round(float((dc > 0).mean()), 3)))
    pd.DataFrame(crows).to_csv(CLASS_BOOT_CSV, index=False, lineterminator="\n")
    p("per-class bootstrap (|delta|>=0.02):")
    for r in crows:
        p(f"  {r['cls']:20s} {r['s5_f1']:.4f} -> {r['seq_s5_f1']:.4f} "
          f"({r['delta']:+.4f}) CI=[{r['lo']:+.4f},{r['hi']:+.4f}] p>0={r['p_gt0']}")
    pd.DataFrame(params_by_fold).to_csv(PARAMS_CSV, index=False, lineterminator="\n")
    p("")
    p("per-class (base -> s5 -> seq_s5):")
    for r in per_class.itertuples(index=False):
        p(f"  {r.cls:22s} n={r.n:4d} {r.base_f1:.4f} -> {r.s5_f1:.4f} -> {r.seq_s5_f1:.4f} "
          f"({r.delta_vs_s5:+.4f})")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())