#!/usr/bin/env python
"""SECTION5 P0 — nested per-class multipliers/thresholds + final submission (Section 5 finalize).

LABEL DISCIPLINE (E1-E10): train_labels.csv is read ONLY as the supervised target and the
evaluation reference for TRAIN ships. No label-derived feature is created; the submission is a
pure function of the frozen test probabilities. No test labels, no sample_submission labels, no
leaderboard, no external data, no token. No data file is modified.

Base (adopted, nested, honest):
  work/reports/ensemble_add_weighted_oof_probs.parquet   (25,000 x 22: ship_id,fold,y,pred,p_*)
  work/reports/ensemble_add_weighted_test_probs.parquet  (15,000 x 20: ship_id,pred,p_*)
Fit on OOF only, never on y/fold as features.

P0 protocol (E2 nested):
  outer = C1 primary folds. For each outer fold k, fit per-class multipliers w_c >= 0
  (argmax over w * p) on the OTHER folds by coordinate ascent on a fixed geometric grid with a
  log-space L2 shrinkage penalty; apply w_k to fold k. The concatenated held-out predictions
  give the nested-tuned OOF macro-F1, compared against the standard argmax base (0.3791).
  The final test rule is the elementwise MEDIAN of the per-fold multipliers (robust, honest);
  a full-OOF fit is also reported for reference.

Deterministic: no RNG at all (fixed grid, fixed sweep order, fixed shrinkage). Two-run
byte-identity for the tracked metrics/submission is verified by md5.

Run (repo root, pinned env):  uv run work/scripts/section5_tune.py
"""
from __future__ import annotations

import hashlib
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "work" / "reports"
FEAT = REPO / "work" / "features"
SEED = 20261210  # project seed policy (never 42/0); this tuner is RNG-free

OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
OVR = OUT / "ovr_ship_scores.parquet"
SUB = REPO / "outputs" / "submission.csv"
SUB_BASE = REPO / "outputs" / "submission_baseline.csv"
SAMPLE = REPO / "sample_submission.csv"

METRICS_CSV = OUT / "section5_metrics.csv"
PER_CLASS_CSV = OUT / "section5_per_class.csv"
FOLD_CSV = OUT / "section5_fold_metrics.csv"
MULT_CSV = OUT / "section5_multipliers.csv"
LOG_PATH = OUT / "section5_output.txt"

# Multiplier grid (geometric, includes 1.0 = no change) and the log-space L2 shrinkage strength.
GRID = np.round(np.geomspace(0.4, 2.5, 15), 4)
LAMBDA = 0.02
ROUNDS = 4
RESCUE_ALPHA_GRID = (0.0, 0.1, 0.2, 0.3, 0.4, 0.6)  # rescue_assist OVR boost (adopted score)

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
    banner("SECTION5 P0 — nested per-class multipliers + submission (SEED=20261210, RNG-free)")
    for f in (OOF, TEST, OVR):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    C = len(classes)
    labels = list(range(C))
    cls_idx = {c: i for i, c in enumerate(classes)}

    oof = pd.read_parquet(OOF).set_index("ship_id")
    y = oof["y"].to_numpy().astype(int)
    folds = oof["fold"].to_numpy().astype(int)
    P = oof[[f"p_{c}" for c in classes]].to_numpy()
    # sanity: frozen base reproduces 0.3791
    base_pred = P.argmax(1)

    def macro_f1(y_true, pred):
        return float(f1_score(y_true, pred, labels=labels, average="macro", zero_division=0))

    base_f1 = macro_f1(y, base_pred)
    p(f"classes: {C}; train {len(y):,}; folds {sorted(set(folds.tolist()))}")
    p(f"base argmax OOF macro-F1 = {base_f1:.4f} (expected 0.3791)")

    # rescue_assist OVR boost: per-ship OOF score aligned to the OOF rows (train split only).
    ovr = pd.read_parquet(OVR)
    ovr_tr = ovr.loc[ovr["split"] == "train"].set_index("ship_id")
    assert (ovr_tr.index.is_unique)
    s_rescue = ovr_tr.reindex(oof.index)["ovr_rescue_assist"].to_numpy().astype(float)
    assert not np.isnan(s_rescue).any(), "rescue OVR OOF score must cover all train rows"
    j_rescue = cls_idx["rescue_assist"]
    p(f"rescue_assist OVR boost available: mean={s_rescue.mean():.4f} "
      f"max={s_rescue.max():.4f}")

    def fit_multipliers(yt, Pt, sr):
        """Coordinate ascent: maximize macro-F1 - LAMBDA*||log w||^2 on a fixed grid.

        `sr` is the rescue_assist OVR score column (already aligned); alpha is swept jointly.
        """
        w = np.ones(C)
        alpha = 0.0

        def score_of(wv, av):
            S = Pt * wv
            S[:, j_rescue] = S[:, j_rescue] + av * sr
            return macro_f1(yt, S.argmax(1)) - LAMBDA * float(np.sum(np.log(wv) ** 2))

        best = score_of(w, alpha)
        for _ in range(ROUNDS):
            for c in range(C):
                cand = [(g, score_of(np.where(np.arange(C) == c, g, w), alpha)) for g in GRID]
                g_best, s_best = max(cand, key=lambda t: t[1])
                w[c] = g_best
                best = max(best, s_best)
            for a in RESCUE_ALPHA_GRID:
                s = score_of(w, a)
                if s > best:
                    best = s
                    alpha = a
        return w, alpha, best

    W = np.zeros((len(set(folds)), C))
    ALPHA = np.zeros(len(set(folds)))
    tuned = np.zeros_like(base_pred)
    fold_rows, fold_ids = [], sorted(set(folds.tolist()))
    for k in fold_ids:
        pool = folds != k
        va = folds == k
        w_k, a_k, obj = fit_multipliers(y[pool], P[pool], s_rescue[pool])
        W[fold_ids.index(k)] = w_k
        ALPHA[fold_ids.index(k)] = a_k
        S = P[va] * w_k
        S[:, j_rescue] += a_k * s_rescue[va]
        tuned[va] = S.argmax(1)
        p(f"  fold {k}: base={macro_f1(y[va], base_pred[va]):.4f} "
          f"tuned={macro_f1(y[va], tuned[va]):.4f} a_rescue={a_k}")
        fold_rows.append(dict(fold=int(k), n=int(va.sum()),
                              base_macro_f1=round(macro_f1(y[va], base_pred[va]), 4),
                              tuned_macro_f1=round(macro_f1(y[va], tuned[va]), 4)))
    tuned_f1 = macro_f1(y, tuned)
    p(f"nested-tuned OOF macro-F1 = {tuned_f1:.4f} (base {base_f1:.4f}, "
      f"delta {tuned_f1 - base_f1:+.4f})")

    # full-OOF fit (reference only; the test rule uses the per-fold median for honesty)
    w_full, a_full, _ = fit_multipliers(y, P, s_rescue)
    w_median = np.median(W, axis=0)
    a_median = float(np.median(ALPHA))
    p("multipliers per fold:")
    for i, k in enumerate(fold_ids):
        p("  fold " + str(k) + ": " + ", ".join(f"{c}={W[i, j]:.2f}"
                                                for j, c in enumerate(classes)))
    p("median  : " + ", ".join(f"{c}={w_median[j]:.2f}" for j, c in enumerate(classes)))
    p(f"rescue alpha per fold={ALPHA.tolist()} median={a_median} full={a_full}")

    # ---------------------------------------------------------------- test submission
    te = pd.read_parquet(TEST).set_index("ship_id")
    Pt = te[[f"p_{c}" for c in classes]].to_numpy()
    ovr_all = ovr.set_index("ship_id")
    s_rescue_te = ovr_all.reindex(te.index)["ovr_rescue_assist"].to_numpy().astype(float)
    assert not np.isnan(s_rescue_te).any(), "rescue OVR score must cover all test rows"
    S_test = Pt * w_median
    S_test[:, j_rescue] += a_median * s_rescue_te
    pred_te = S_test.argmax(1)
    pred_labels = [classes[i] for i in pred_te]

    # backup the existing submission, then write the new one in sample_submission id order
    if SUB.exists() and not SUB_BASE.exists():
        shutil.copyfile(SUB, SUB_BASE)
        p(f"backup: {SUB.relative_to(REPO)} -> {SUB_BASE.relative_to(REPO)}")
    sample = pd.read_csv(SAMPLE)
    new_sub = pd.DataFrame({"id": sample["id"], "label": pd.Series(pred_labels,
                                                                  index=te.index)
                            .reindex(sample["id"]).to_numpy()})
    assert len(new_sub) == 15000, "submission must have exactly 15,000 rows"
    assert new_sub["id"].is_unique, "submission ids must be unique"
    assert set(new_sub["id"]) == set(sample["id"]), "submission ids must match sample ids"
    assert new_sub["label"].isin(classes).all(), "labels must be exact 18 spellings"
    assert not new_sub["label"].isna().any(), "no NaN labels allowed"
    new_sub.to_csv(SUB, index=False, lineterminator="\n")
    p(f"wrote {SUB.relative_to(REPO)}: {new_sub.shape}; label counts "
      f"{new_sub['label'].value_counts().to_dict()}")

    # ---------------------------------------------------------------- metrics artifacts
    prec_b, rec_b, f1_b, sup = precision_recall_fscore_support(y, base_pred, labels=labels,
                                                               zero_division=0)
    prec_t, rec_t, f1_t, _ = precision_recall_fscore_support(y, tuned, labels=labels,
                                                             zero_division=0)
    per_class = pd.DataFrame(dict(cls=classes, n=sup.astype(int),
                                  base_f1=np.round(f1_b, 4), tuned_f1=np.round(f1_t, 4),
                                  base_precision=np.round(prec_b, 4),
                                  tuned_precision=np.round(prec_t, 4),
                                  base_recall=np.round(rec_b, 4),
                                  tuned_recall=np.round(rec_t, 4)))
    metrics = pd.DataFrame([
        dict(model="ensemble_add_weighted_argmax", oof_macro_f1=round(base_f1, 4)),
        dict(model="ensemble_add_weighted_nested_tuned", oof_macro_f1=round(tuned_f1, 4)),
        dict(model="delta_tuned_vs_base", oof_macro_f1=round(tuned_f1 - base_f1, 5)),
    ])
    mult_rows = [dict(fold=int(k), **{c: round(W[i, j], 4) for j, c in enumerate(classes)},
                      rescue_alpha=ALPHA[i]) for i, k in enumerate(fold_ids)]
    mult_rows.append(dict(fold="full_oof", **{c: round(w_full[j], 4)
                                              for j, c in enumerate(classes)},
                          rescue_alpha=a_full))
    mult_rows.append(dict(fold="median", **{c: round(w_median[j], 4)
                                            for j, c in enumerate(classes)},
                          rescue_alpha=a_median))
    metrics.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    per_class.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(mult_rows).to_csv(MULT_CSV, index=False, lineterminator="\n")

    p("")
    p("per-class F1 (base -> tuned):")
    for r in per_class.itertuples(index=False):
        p(f"  {r.cls:22s} n={r.n:4d} {r.base_f1:.4f} -> {r.tuned_f1:.4f}")
    p(f"tracked: {METRICS_CSV.name}, {PER_CLASS_CSV.name}, {FOLD_CSV.name}, {MULT_CSV.name}")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
