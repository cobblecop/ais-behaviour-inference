#!/usr/bin/env python
"""SEQP-MERGE — evaluate the pretrained sequence model as an ensemble member.

LABEL DISCIPLINE (W-SEQPM-1): train_labels.csv is read only as the supervised target/evaluation
reference for TRAIN ships. The seqp OOF/test probabilities come from the private kernel
(pretraining was label-free, fine-tune used TRAIN labels only). No test/unlabelled labels, no
sample_submission labels, no leaderboard, no external data. No data file is modified.
outputs/submission.csv is NEVER overwritten; a candidate outputs/submission_seqp.csv is written
only if a comparison CI decisively excludes 0.

Evaluations:
  1. seqp-alone C1 OOF macro-F1/top-1/per-class (cf. prior supervised SEQ 0.3205).
  2. Plain nested ensemble-add: per outer fold k, w in [0,1] (grid 0.05) fitted on folds != k,
     applied to fold k -> `(1-w) base + w seqp`; compare to base 0.3791.
  3. Section 5 nested per-class blend beta_c + multiplier w_c + rescue alpha (coordinate ascent
     on folds != k), plus the selective rescue-only blend; compare to Section 5 0.3844 / 0.3879.
  4. Paired bootstrap (1,000, seed 20261210) for every comparison.
  5. Candidate submission only if a CI excludes 0.

Run (repo root): uv run work/scripts/seqp_merge.py
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
SEQ_DIR = Path(os.environ.get("SEQP_SEQ_DIR", REPO / "work" / "kaggle" / "seq-pretrain-out"))
SEED = 20261210
N_BOOT = 1000
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)
GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
BETA_GRID = np.round(np.arange(0.0, 1.0001, 0.1), 2)
ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)
LAMBDA = 0.02
ROUNDS = 4

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
SEQ_OOF = SEQ_DIR / "seqp_oof_probs.parquet"
SEQ_TEST = SEQ_DIR / "seqp_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission_seqp.csv"

METRICS_CSV = OUT / "seqp_merge_metrics.csv"
PER_CLASS_CSV = OUT / "seqp_merge_per_class.csv"
FOLD_CSV = OUT / "seqp_merge_fold_metrics.csv"
BOOT_CSV = OUT / "seqp_merge_bootstrap.csv"
WEIGHT_CSV = OUT / "seqp_merge_weights.csv"
PARAMS_CSV = OUT / "seqp_merge_params.csv"
CLASS_BOOT_CSV = OUT / "seqp_merge_class_bootstrap.csv"
LOG_PATH = OUT / "seqp_merge_output.txt"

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
    banner("SEQP-MERGE — pretrained sequence model as a nested ensemble member (SEED=20261210)")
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
    cls_idx = {c: i for i, c in enumerate(classes)}

    base = pd.read_parquet(BASE_OOF).set_index("ship_id")
    y = base["y"].to_numpy().astype(int)
    folds = base["fold"].to_numpy().astype(int)
    fold_ids = sorted(np.unique(folds).tolist())
    Pb = base[[f"p_{c}" for c in classes]].to_numpy()

    seq = pd.read_parquet(SEQ_OOF).set_index("ship_id")
    p(f"seqp OOF: {seq.shape}; columns={list(seq.columns)[:4]} ...")
    assert len(seq) == len(base), "seqp OOF row count must be 25,000"
    seq = seq.reindex(base.index)
    assert not seq[[f"p_{c}" for c in classes]].isna().any().any(), "seqp OOF id alignment failed"
    if "y" in seq.columns:
        assert (seq["y"].to_numpy().astype(int) == y).all(), "seqp OOF y mismatch"
    if "fold" in seq.columns:
        assert (seq["fold"].to_numpy().astype(int) == folds).all(), "seqp OOF fold mismatch"
    Ps = seq[[f"p_{c}" for c in classes]].to_numpy()

    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[base.index, "ovr_rescue_assist"].to_numpy(float)
    j_rescue = cls_idx["rescue_assist"]

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    # ---- Section 5 baseline OOF reconstructed from its per-fold multipliers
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
    seqp_f1 = macro(Ps.argmax(1))
    seqp_top1 = float((Ps.argmax(1) == y).mean())
    p(f"base argmax OOF={base_f1:.4f}; Section5 reconstructed OOF={s5_f1:.4f} (expect 0.3844)")
    p(f"seqp-alone argmax OOF={seqp_f1:.4f} top-1={seqp_top1:.4f} (prior supervised SEQ 0.3205)")

    # ---------------------------------------------------------------- plain nested add
    banner("1. plain nested ensemble-add (w_seqp fitted on folds != k)")
    W = np.zeros(len(fold_ids))
    P_add = np.zeros_like(Pb)
    add_rows = []
    for i, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        best_w, best_s = 0.0, -1.0
        for w in W_GRID:
            s = macro(((1.0 - w) * Pb[pool] + w * Ps[pool]).argmax(1), y[pool])
            if s > best_s:
                best_s, best_w = s, float(w)
        W[i] = best_w
        P_add[va] = (1.0 - best_w) * Pb[va] + best_w * Ps[va]
        add_rows.append(dict(fold=int(k), w_seqp=best_w,
                             base=round(macro(Pb[va].argmax(1), y[va]), 4),
                             seqp=round(macro(Ps[va].argmax(1), y[va]), 4),
                             add=round(macro(P_add[va].argmax(1), y[va]), 4)))
        p(f"  fold {k}: w_seqp={best_w} base={add_rows[-1]['base']} "
          f"seqp={add_rows[-1]['seqp']} add={add_rows[-1]['add']}")
    add_f1 = macro(P_add.argmax(1))
    w_med = float(np.median(W))
    p(f"plain nested add OOF={add_f1:.4f} (base {base_f1:.4f}); median w_seqp={w_med}")

    # ---------------------------------------------------------------- nested joint fit
    banner("2. nested per-class blend beta_c + multiplier w_c + rescue alpha (folds != k)")
    params_by_fold = []
    P_aug = np.zeros_like(Pb)
    P_sel = np.zeros_like(Pb)
    sel_rescue = []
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
        B = (1.0 - beta[None, :]) * Pb[va] + beta[None, :] * Ps[va]
        S = B * w[None, :]
        S[:, j_rescue] += alpha * s_rescue[va]
        P_aug[va] = S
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
    p(f"sequence-augmented Section5 nested OOF={aug_f1:.4f} "
      f"(Section5 {s5_f1:.4f}, delta {aug_f1 - s5_f1:+.4f})")
    p(f"selective (rescue-only) nested OOF={sel_f1:.4f} (delta vs Section5 {sel_f1 - s5_f1:+.4f})")

    # ---------------------------------------------------------------- bootstrap + per-class
    rng = np.random.default_rng(SEED)
    d_add, d_add_s5, d_aug, d_sel = (np.empty(N_BOOT), np.empty(N_BOOT), np.empty(N_BOOT),
                                     np.empty(N_BOOT))
    p_add, pa, psel, ps5, pb_ = (P_add.argmax(1), P_aug.argmax(1), P_sel.argmax(1),
                                 P_s5.argmax(1), Pb.argmax(1))
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        yi = y[idx]
        m_add, m_s5 = macro(p_add[idx], yi), macro(ps5[idx], yi)
        d_add[i] = m_add - macro(pb_[idx], yi)
        d_add_s5[i] = m_add - m_s5
        d_aug[i] = macro(pa[idx], yi) - m_s5
        d_sel[i] = macro(psel[idx], yi) - m_s5

    def boot(name, ds, delta):
        return dict(comparison=name, delta=round(float(delta), 5),
                    lo=round(float(np.quantile(ds, 0.025)), 5),
                    hi=round(float(np.quantile(ds, 0.975)), 5),
                    p_gt0=round(float((ds > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)

    b_add_base = boot("add_vs_base", d_add, add_f1 - base_f1)
    b_add_s5 = boot("plain_add_vs_section5", d_add_s5, add_f1 - s5_f1)
    b_aug_s5 = boot("seqp_augmented_vs_section5", d_aug, aug_f1 - s5_f1)
    b_sel_s5 = boot("seqp_selective_vs_section5", d_sel, sel_f1 - s5_f1)
    b_aug_add = boot("seqp_augmented_vs_plain_add", d_aug, aug_f1 - add_f1)
    for b in (b_add_base, b_add_s5, b_aug_s5, b_sel_s5, b_aug_add):
        p(f"bootstrap {b['comparison']}: delta={b['delta']:+.5f} "
          f"CI=[{b['lo']:+.5f},{b['hi']:+.5f}] p>0={b['p_gt0']}")

    # Adoption must beat the CURRENT best (Section 5 0.3844) with a CI excluding 0;
    # beating only the weaker base (0.3791) is not enough to replace the live submission.
    adopted_overall = bool(aug_f1 > s5_f1 and b_aug_s5["lo"] > 0)
    adopted_selective = bool(sel_f1 > s5_f1 and b_sel_s5["lo"] > 0)
    adopted_add = bool(add_f1 > s5_f1 and b_add_s5["lo"] > 0)
    adopted = bool(adopted_overall or adopted_selective or adopted_add)
    p(f"adopted_overall={adopted_overall} adopted_selective={adopted_selective} "
      f"adopted_plain_add={adopted_add} (vs Section5) -> adopted={adopted}")

    # ---------------------------------------------------------------- per-class
    _, _, f1_b, sup = precision_recall_fscore_support(y, pb_, labels=labels, zero_division=0)
    _, _, f1_s5, _ = precision_recall_fscore_support(y, ps5, labels=labels, zero_division=0)
    _, _, f1_aug, _ = precision_recall_fscore_support(y, pa, labels=labels, zero_division=0)
    _, _, f1_add, _ = precision_recall_fscore_support(y, p_add, labels=labels, zero_division=0)
    _, _, f1_seqp_alone, _ = precision_recall_fscore_support(y, Ps.argmax(1), labels=labels,
                                                             zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  seqp_alone_f1=np.round(f1_seqp_alone, 4),
                                  base_f1=np.round(f1_b, 4), add_f1=np.round(f1_add, 4),
                                  s5_f1=np.round(f1_s5, 4), seqp_aug_f1=np.round(f1_aug, 4)))
    per_class["delta_aug_vs_s5"] = np.round(f1_aug - f1_s5, 4)

    # ---------------------------------------------------------------- candidate submission
    if adopted:
        banner("3. adopted -> candidate outputs/submission_seqp.csv (submission.csv untouched)")
        te = pd.read_parquet(BASE_TEST).set_index("ship_id")
        st = pd.read_parquet(SEQ_TEST).set_index("ship_id")
        assert len(st) == len(te), "seqp test row count must be 15,000"
        st = st.reindex(te.index)
        assert not st[[f"p_{c}" for c in classes]].isna().any().any()
        Qb = te[[f"p_{c}" for c in classes]].to_numpy()
        Qs = st[[f"p_{c}" for c in classes]].to_numpy()
        med = mult.loc[mult["fold"] == "median"].iloc[0]
        wc = np.array([float(med[c]) for c in classes])
        alpha = float(med["rescue_alpha"])
        rescue = ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        if adopted_overall:
            # per-class blend at the median fitted beta (Section 5 multipliers + rescue)
            beta_med = np.array([float(np.median([float(dict(
                kv.split("=") for kv in r["beta"].split(";"))[c]) for r in params_by_fold]))
                for c in classes])
            S = ((1.0 - beta_med)[None, :] * Qb + beta_med[None, :] * Qs) * wc[None, :]
            S[:, j_rescue] += alpha * rescue
        elif adopted_add:
            # plain nested add at the median w_seqp, then Section 5 multipliers + rescue
            Qblend = (1.0 - w_med) * Qb + w_med * Qs
            S = Qblend * wc[None, :]
            S[:, j_rescue] += alpha * rescue
        else:
            # only the selective rescue-only rule was adopted: keep the Section 5 score matrix
            S = Qb * wc[None, :]
            S[:, j_rescue] += alpha * rescue
        if adopted_selective:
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
        p(f"wrote {SUB.relative_to(REPO)}; distribution {sub['label'].value_counts().to_dict()}")
    else:
        p("not adopted -> no candidate submission written")

    # ---------------------------------------------------------------- artifacts
    pd.DataFrame([
        dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="seqp_alone_argmax", oof_macro_f1=round(seqp_f1, 4)),
        dict(model="plain_seqp_add_nested", oof_macro_f1=round(add_f1, 4)),
        dict(model="section5_nested_tuned", oof_macro_f1=round(s5_f1, 4)),
        dict(model="seqp_s5_augmented_nested", oof_macro_f1=round(aug_f1, 4)),
        dict(model="seqp_s5_selective_nested", oof_macro_f1=round(sel_f1, 4)),
        dict(model="adopted", oof_macro_f1=float(adopted)),
    ]).to_csv(METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fold_rows = [dict(fold=r["fold"], w_seqp=r["w_seqp"], base=r["base"], seqp=r["seqp"],
                      add=r["add"]) for r in add_rows]
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame([b_add_base, b_add_s5, b_aug_s5, b_sel_s5, b_aug_add]).to_csv(
        BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame([dict(fold=int(k), w_seqp=W[i]) for i, k in enumerate(fold_ids)]
                 + [dict(fold="median", w_seqp=w_med)]).to_csv(WEIGHT_CSV, index=False,
                                                               lineterminator="\n")
    pd.DataFrame(params_by_fold).to_csv(PARAMS_CSV, index=False, lineterminator="\n")
    # per-class bootstrap for material movers (|delta aug vs s5| >= 0.02)
    movers = [i for i in range(C) if abs(f1_aug[i] - f1_s5[i]) >= 0.02]
    crows = []
    rngc = np.random.default_rng(SEED)
    for i in movers:
        dc = np.empty(N_BOOT)
        for b in range(N_BOOT):
            idx = rngc.integers(0, len(y), len(y))
            dc[b] = (f1_score(y[idx], pa[idx], labels=[i], average="macro", zero_division=0)
                     - f1_score(y[idx], ps5[idx], labels=[i], average="macro", zero_division=0))
        crows.append(dict(cls=classes[i], n=int(sup[i]),
                          s5_f1=round(float(f1_s5[i]), 4),
                          seqp_aug_f1=round(float(f1_aug[i]), 4),
                          delta=round(float(f1_aug[i] - f1_s5[i]), 4),
                          lo=round(float(np.quantile(dc, 0.025)), 4),
                          hi=round(float(np.quantile(dc, 0.975)), 4),
                          p_gt0=round(float((dc > 0).mean()), 3)))
    pd.DataFrame(crows).to_csv(CLASS_BOOT_CSV, index=False, lineterminator="\n")
    p("per-class bootstrap (|delta|>=0.02):")
    for r in crows:
        p(f"  {r['cls']:20s} {r['s5_f1']:.4f} -> {r['seqp_aug_f1']:.4f} "
          f"({r['delta']:+.4f}) CI=[{r['lo']:+.4f},{r['hi']:+.4f}] p>0={r['p_gt0']}")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
