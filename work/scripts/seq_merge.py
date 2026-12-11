#!/usr/bin/env python
"""SEQ-MERGE — evaluate the Kaggle sequence model as an ensemble member (nested add).

LABEL DISCIPLINE (W-SEQM-1): train_labels.csv is read only as the supervised target/evaluation
reference for TRAIN ships. Sequence features are label-free; the seq OOF/test probabilities come
from the private kernel. No test/unlabelled labels, no sample_submission labels, no leaderboard.
No data file is modified. outputs/submission.csv is NEVER overwritten; a candidate
outputs/submission_seq.csv is written only if the nested add is adopted.

Pipeline:
  1. Load seq OOF/test probs (work/kaggle/seq-out) and the ensemble_add_weighted base.
  2. Sequence-alone C1 OOF macro-F1/top-1/per-class.
  3. Nested ensemble-add: for outer fold k, weight w in [0,1] (grid 0.05) fitted on folds != k,
     applied to fold k -> nested OOF `(1-w) base + w seq`. Compare with 0.3791 (base) and 0.3844
     (Section 5 nested multipliers, reconstructed from section5_multipliers.csv).
  4. Paired bootstrap (1,000, seed 20261210) of the nested add vs base and vs Section 5.
  5. If the nested add beats Section 5 and the CI vs base excludes 0: apply the Section 5 median
     multipliers + rescue alpha to the combined test probs and write outputs/submission_seq.csv.

Run (repo root): uv run work/scripts/seq_merge.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
SEQ_DIR = REPO / "work" / "kaggle" / "seq-out"
SEED = 20261210
N_BOOT = 1000
W_GRID = np.round(np.arange(0.0, 1.0001, 0.05), 2)

BASE_OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
BASE_TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
SEQ_OOF = SEQ_DIR / "seq_oof_probs.parquet"
SEQ_TEST = SEQ_DIR / "seq_test_probs.parquet"
MULT = OUT / "section5_multipliers.csv"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission_seq.csv"

METRICS_CSV = OUT / "seq_merge_metrics.csv"
PER_CLASS_CSV = OUT / "seq_merge_per_class.csv"
FOLD_CSV = OUT / "seq_merge_fold_metrics.csv"
BOOT_CSV = OUT / "seq_merge_bootstrap.csv"
WEIGHT_CSV = OUT / "seq_merge_weights.csv"
LOG_PATH = OUT / "seq_merge_output.txt"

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
    banner("SEQ-MERGE — sequence model as a nested ensemble member (SEED=20261210)")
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
    P_base = base[[f"p_{c}" for c in classes]].to_numpy()
    assert abs(f1_score(y, P_base.argmax(1), labels=labels, average="macro",
                        zero_division=0) - 0.3791) < 5e-4

    seq = pd.read_parquet(SEQ_OOF).set_index("ship_id")
    p(f"seq OOF: {seq.shape}; columns={list(seq.columns)[:4]} ...")
    assert len(seq) == len(base), "seq OOF row count must be 25,000"
    seq = seq.reindex(base.index)
    assert not seq[[f"p_{c}" for c in classes]].isna().any().any(), "seq OOF id alignment failed"
    if "y" in seq.columns:
        assert (seq["y"].to_numpy().astype(int) == y).all(), "seq OOF y mismatch"
    if "fold" in seq.columns:
        assert (seq["fold"].to_numpy().astype(int) == folds).all(), "seq OOF fold mismatch"
    P_seq = seq[[f"p_{c}" for c in classes]].to_numpy()

    def macro(pred, yy=y):
        return float(f1_score(yy, pred, labels=labels, average="macro", zero_division=0))

    base_f1 = macro(P_base.argmax(1))
    seq_f1 = macro(P_seq.argmax(1))
    seq_top1 = float((P_seq.argmax(1) == y).mean())
    p(f"base argmax OOF macro-F1 = {base_f1:.4f}")
    p(f"seq   argmax OOF macro-F1 = {seq_f1:.4f} (top-1 {seq_top1:.4f})")

    # ---- Section 5 nested OOF predictions reconstructed from the per-fold multipliers
    mult = pd.read_csv(MULT)
    P_s5 = np.zeros_like(P_base)
    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[base.index, "ovr_rescue_assist"].to_numpy(float)
    j_rescue = cls_idx["rescue_assist"]
    for _, row in mult[mult["fold"].astype(str).str.isdigit()].iterrows():
        k = int(row["fold"])
        w = np.array([float(row[c]) for c in classes])
        a = float(row["rescue_alpha"])
        m = folds == k
        S = P_base[m] * w[None, :]
        S[:, j_rescue] += a * s_rescue[m]
        P_s5[m] = S
    s5_f1 = macro(P_s5.argmax(1))
    p(f"Section5 nested-tuned OOF macro-F1 (reconstructed) = {s5_f1:.4f}")

    # ---- nested ensemble add: w fitted per outer fold on folds != k
    W = np.zeros(len(fold_ids))
    P_add = np.zeros_like(P_base)
    fold_rows = []
    for i, k in enumerate(fold_ids):
        pool = folds != k
        va = folds == k
        best_w, best_s = 0.0, -1.0
        for w in W_GRID:
            mix = (1.0 - w) * P_base[pool] + w * P_seq[pool]
            s = macro(mix.argmax(1), y[pool])
            if s > best_s:
                best_s, best_w = s, float(w)
        W[i] = best_w
        P_add[va] = (1.0 - best_w) * P_base[va] + best_w * P_seq[va]
        fold_rows.append(dict(fold=int(k), w_seq=best_w,
                              base=round(macro(P_base[va].argmax(1), y[va]), 4),
                              seq=round(macro(P_seq[va].argmax(1), y[va]), 4),
                              add=round(macro(P_add[va].argmax(1), y[va]), 4)))
        p(f"  fold {k}: w_seq={best_w} base={fold_rows[-1]['base']} "
          f"seq={fold_rows[-1]['seq']} add={fold_rows[-1]['add']}")
    add_f1 = macro(P_add.argmax(1))
    p(f"nested add OOF macro-F1 = {add_f1:.4f} (base {base_f1:.4f}, s5 {s5_f1:.4f})")

    # ---- bootstrap (paired, seed 20261210)
    def boot_delta(pred_a, pred_b):
        rng = np.random.default_rng(SEED)
        ds = np.empty(N_BOOT)
        for i in range(N_BOOT):
            idx = rng.integers(0, len(y), len(y))
            ds[i] = (macro(pred_b[idx], y[idx]) - macro(pred_a[idx], y[idx]))
        return dict(delta=round(float(macro(pred_b) - macro(pred_a)), 5),
                    lo=round(float(np.quantile(ds, 0.025)), 5),
                    hi=round(float(np.quantile(ds, 0.975)), 5),
                    p_gt0=round(float((ds > 0).mean()), 3))

    b_vs_base = boot_delta(P_base.argmax(1), P_add.argmax(1))
    b_vs_s5 = boot_delta(P_s5.argmax(1), P_add.argmax(1))
    p(f"add vs base: delta={b_vs_base['delta']:+.5f} "
      f"CI=[{b_vs_base['lo']:+.5f},{b_vs_base['hi']:+.5f}] p>0={b_vs_base['p_gt0']}")
    p(f"add vs s5  : delta={b_vs_s5['delta']:+.5f} "
      f"CI=[{b_vs_s5['lo']:+.5f},{b_vs_s5['hi']:+.5f}] p>0={b_vs_s5['p_gt0']}")

    adopted = bool(add_f1 > s5_f1 and b_vs_base["lo"] > 0)

    # ---- per-class
    prec, rec, f1s, sup = precision_recall_fscore_support(y, P_add.argmax(1), labels=labels,
                                                          zero_division=0)
    pb, _, f1b, _ = precision_recall_fscore_support(y, P_base.argmax(1), labels=labels,
                                                    zero_division=0)
    ps, _, f1s5, _ = precision_recall_fscore_support(y, P_s5.argmax(1), labels=labels,
                                                     zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_f1=np.round(f1b, 4), s5_f1=np.round(f1s5, 4),
                                  add_f1=np.round(f1s, 4)))
    per_class["delta_add_vs_s5"] = np.round(f1s - f1s5, 4)

    # ---- candidate submission
    w_med = float(np.median(W))
    p(f"median seq weight = {w_med}; adopted={adopted}")
    if adopted:
        banner("5. adopted -> candidate outputs/submission_seq.csv (submission.csv untouched)")
        te = pd.read_parquet(BASE_TEST).set_index("ship_id")
        seqte = pd.read_parquet(SEQ_TEST).set_index("ship_id")
        assert len(seqte) == len(te), "seq test row count must be 15,000"
        seqte = seqte.reindex(te.index)
        assert not seqte[[f"p_{c}" for c in classes]].isna().any().any()
        Pt = (1.0 - w_med) * te[[f"p_{c}" for c in classes]].to_numpy() \
            + w_med * seqte[[f"p_{c}" for c in classes]].to_numpy()
        med = mult.loc[mult["fold"] == "median"].iloc[0]
        wc = np.array([float(med[c]) for c in classes])
        alpha = float(med["rescue_alpha"])
        S = Pt * wc[None, :]
        S[:, j_rescue] += alpha * ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        pred = [classes[i] for i in S.argmax(1)]
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series(pred, index=te.index.to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and sub["id"].is_unique
        assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
        assert not sub["label"].isna().any() and not sub["id"].duplicated().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"wrote {SUB.relative_to(REPO)}; distribution "
          f"{sub['label'].value_counts().to_dict()}")
    else:
        p("not adopted -> no candidate submission written")

    # ---- artifacts
    pd.DataFrame([
        dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="seq_alone_argmax", oof_macro_f1=round(seq_f1, 4)),
        dict(model="section5_nested_tuned", oof_macro_f1=round(s5_f1, 4)),
        dict(model="seq_ensemble_add_nested", oof_macro_f1=round(add_f1, 4)),
        dict(model="adopted", oof_macro_f1=float(adopted)),
    ]).to_csv(METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame([dict(comparison="add_vs_base", **b_vs_base, n_boot=N_BOOT, seed=SEED),
                  dict(comparison="add_vs_section5", **b_vs_s5, n_boot=N_BOOT, seed=SEED)]
                 ).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    pd.DataFrame([dict(fold=int(k), w_seq=W[i]) for i, k in enumerate(fold_ids)]
                 + [dict(fold="median", w_seq=w_med)]).to_csv(WEIGHT_CSV, index=False,
                                                              lineterminator="\n")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())