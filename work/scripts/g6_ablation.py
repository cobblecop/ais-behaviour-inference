#!/usr/bin/env python
"""G6-ABLATION — controlled value test of the FE2 Group 6 encounter block on LGBM-A.

Variants (the ONLY thing that changes is the feature matrix; folds, seed, model and weights
are identical across all three):
  A  FE1 only        : 53 KEEP as-is + 55 RELATIVISE via fe1.fold_relativise()  (108 cols)
  B  A + G6 KEEP     : + the 33 FE2 Group-6 KEEP columns, raw, NaN preserved     (141 cols)
  C  B + G6 REL      : + the 7 FE2 Group-6 RELATIVISE columns through a label-free
                       per-sea/per-fold rank transform (g6_relativise)            (148 cols)

LABEL DISCIPLINE (W-ABL-1): `train_labels.csv` is read ONLY as the supervised target and the
evaluation reference for the 25,000 TRAIN ships. It is never a feature, prior, threshold,
pseudo-label or test-side statistic. No label-derived feature is added; the Group 6 block and
the transform below never read a label. No DROP column is used. No test ship is trained on and
the existing submission is not touched.

Run (repo root, pinned env):
  uv run work/scripts/g6_ablation.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (confusion_matrix, f1_score, precision_recall_fscore_support)

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
VARIANTS = ("A", "B", "C")

FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"
G6_PARQUET = FEAT / "fe2_encounter.parquet"
G6_MANIFEST = FEAT / "fe2_manifest.csv"
FOLDS = OUT / "c1_folds_primary.csv"

OOF_PARQUET = {v: OUT / f"g6_oof_probs_{v.lower()}.parquet" for v in VARIANTS}
METRICS_CSV = OUT / "g6_metrics.csv"
PER_CLASS_CSV = OUT / "g6_per_class.csv"
FOLD_CSV = OUT / "g6_fold_metrics.csv"
BOOT_CSV = OUT / "g6_bootstrap.csv"
CONFUSION_CSV = {v: OUT / f"g6_confusion_{v.lower()}.csv" for v in VARIANTS}
PAIRWISE_CSV = OUT / "g6_pairwise_confusion.csv"
LOG_PATH = OUT / "g6_ablation_output.txt"

N_BOOT = 1000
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


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def g6_relativise(frame: pd.DataFrame, train_mask: np.ndarray, feats: list[str],
                  domain: np.ndarray) -> pd.DataFrame:
    """LABEL-FREE per-sea/per-fold rank transform for the Group 6 RELATIVISE columns.

    For every feature and every domain d:
      * AS (d=0): the 101 reference quantiles are fitted on THIS FOLD's TRAINING ships only.
      * BB (d=1): the reference is the label-free unlabelled+test pool (all BB rows).
    Finite values are mapped by piecewise-linear interpolation of those quantiles into [0, 1];
    NaN is PRESERVED (no imputation), because 92 % of AS ships have no encounter at all and
    mapping "no encounter" to rank 0 would fabricate a value. No label is read anywhere.
    Mirrors fe1.fold_relativise() so the FE1 and G6 RELATIVISE columns share one convention.
    """
    out = pd.DataFrame(index=frame.index)
    for f in feats:
        col = frame[f].astype(float).to_numpy()
        vals = np.full(len(frame), np.nan)
        for d in (0, 1):
            is_d = domain == d
            ref = col[is_d & train_mask] if d == 0 else col[is_d]
            ref = ref[np.isfinite(ref)]
            if len(ref) < 10 or np.nanmax(ref) == np.nanmin(ref):
                vals[is_d] = np.where(np.isfinite(col[is_d]), 0.5, np.nan)
                continue
            q = np.quantile(ref, np.linspace(0.0, 1.0, 101))
            q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12
            x = col[is_d]
            vals[is_d] = np.where(np.isfinite(x), np.interp(x, q, np.linspace(0.0, 1.0, 101)),
                                  np.nan)
        out[f] = vals
    return out


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    banner("G6-ABLATION — Group 6 value on LGBM-A (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only")
    p("        (W-ABL-1: no label-derived feature, no prior, no threshold, no leaderboard, no token)")

    base_mod = load_module("baseline_mod", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = base_mod.load_fe1_module()

    # ---------------------------------------------------------------- 1. feature sets
    banner("1. feature sets (FE1 gate + FE2 Group-6 gate, DROP never)")
    man1 = pd.read_csv(FE1_MANIFEST)
    keep1 = man1.loc[man1.decision == "KEEP", "feature"].tolist()
    rel1 = man1.loc[man1.decision == "RELATIVISE", "feature"].tolist()
    drop1 = man1.loc[man1.decision == "DROP", "feature"].tolist()

    man6 = pd.read_csv(G6_MANIFEST)
    keep6 = man6.loc[man6.decision == "KEEP", "feature"].tolist()
    rel6 = man6.loc[man6.decision == "RELATIVISE", "feature"].tolist()
    drop6 = man6.loc[man6.decision == "DROP", "feature"].tolist()

    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    g6 = pd.read_parquet(G6_PARQUET)

    missing = ([c for c in keep1 if c not in base.columns]
               + [c for c in rel1 if c not in raw.columns]
               + [c for c in keep6 + rel6 if c not in g6.columns])
    if missing:
        raise RuntimeError(f"missing features: {missing}")
    drop_hits = sorted(set(drop1 + drop6) & (set(base.columns) | set(g6.columns)))
    p(f"  FE1 : KEEP={len(keep1)} REL={len(rel1)} DROP={len(drop1)} -> {len(keep1) + len(rel1)}")
    p(f"  G6  : KEEP={len(keep6)} REL={len(rel6)} DROP={len(drop6)}            -> "
      f"{len(keep6)} raw + {len(rel6)} relativised")
    p(f"  DROP columns present in the source caches (never selected): {drop_hits or 'none'}")

    # align Group 6 on ship_id into the FE1 row order (NaN is allowed and kept)
    g6_al = g6.set_index("ship_id").reindex(base["ship_id"]).reset_index()
    if len(g6_al) != len(base) or g6_al["ship_id"].isna().any():
        raise RuntimeError("Group 6 alignment on ship_id failed")
    domain = base["domain"].to_numpy()
    if not np.array_equal(g6_al["domain"].to_numpy(), domain):
        raise RuntimeError("Group 6 domain disagrees with FE1 domain after alignment")
    tr_mask = (base["split"] == "train").to_numpy()
    tr_ships = base.loc[tr_mask, "ship_id"].reset_index(drop=True)
    p(f"  aligned Group 6 rows={len(g6_al)} (train {int(tr_mask.sum())}), NaN kept: "
      f"enc_partners_n train NaN share={g6_al.loc[tr_mask, 'enc_partners_n'].isna().mean():.4f}")

    # ---------------------------------------------------------------- 2. labels + folds
    banner("2. target and C1 primary folds (consumed verbatim; identical for A/B/C)")
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = tr_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y.isna().any():
        raise RuntimeError("train labels missing for some train ships")
    y = y.map(cls_idx).to_numpy()
    folds = tr_ships.map(pd.read_csv(FOLDS).set_index("ship_id")["fold"]).to_numpy().astype(int)
    labels = list(range(len(classes)))
    p("  fold sizes: " + ", ".join(f"{k}={int((folds == k).sum())}" for k in sorted(np.unique(folds))))

    # ---------------------------------------------------------------- 3. OOF loop
    banner("3. OOF predictions on the 5 C1 folds (LGBM-A hyperparameters identical to BASE)")
    probs = {v: np.zeros((len(y), len(classes))) for v in VARIANTS}
    col_counts = {}
    for k in sorted(np.unique(folds)):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        as_train = np.zeros(len(base), dtype=bool)
        as_train[np.where(tr_mask)[0][tr_idx]] = True

        x_rel1 = fe1.fold_relativise(raw, as_train, rel1, domain)
        x_a = pd.concat([base[keep1].reset_index(drop=True),
                         x_rel1.loc[:, rel1].reset_index(drop=True)], axis=1)
        x_b = pd.concat([x_a, g6_al[keep6].reset_index(drop=True)], axis=1)
        x_rel6 = g6_relativise(g6_al, as_train, rel6, domain)
        x_c = pd.concat([x_b, x_rel6.reset_index(drop=True)], axis=1)

        frames = {"A": x_a, "B": x_b, "C": x_c}
        if k == 0:
            col_counts = {v: len(frames[v].columns) for v in VARIANTS}
            p("  feature counts: " + ", ".join(f"{v}={col_counts[v]}" for v in VARIANTS))
        for v in VARIANTS:
            X = frames[v]
            Xtr, Xva = base_mod.as_categorical(X.iloc[np.where(tr_mask)[0][tr_idx]],
                                               X.iloc[np.where(tr_mask)[0][va_idx]])
            ytr = y[tr_idx]
            wtr = base_mod.balanced_weights(ytr)
            clf = base_mod.fit_lgb(Xtr, ytr, wtr, len(classes), leaves=15, lr=0.10, ff=0.8,
                                   subsample=0.9, min_child=20, max_bin=255)
            pr = clf.predict_proba(Xva)
            if pr.shape[1] != len(classes):
                raise RuntimeError(f"fold {k} variant {v}: predict_proba returned {pr.shape}")
            probs[v][va_idx] = pr
        p(f"  fold {k}: n_train={len(tr_idx)} n_val={len(va_idx)} A/B/C done")

    # ---------------------------------------------------------------- 4. OOF metrics
    banner("4. OOF metrics (macro-F1 is the decision metric; argmax, no thresholds)")
    rows, preds = [], {}
    for v in VARIANTS:
        pred = probs[v].argmax(axis=1)
        preds[v] = pred
        rows.append(dict(variant=v, oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                         oof_accuracy=round(float((pred == y).mean()), 4), n=len(y),
                         n_features=col_counts[v]))
    met = pd.DataFrame(rows)
    met["d_macro_f1_vs_A"] = (met.oof_macro_f1 - met.loc[met.variant == "A", "oof_macro_f1"].iat[0]).round(4)
    met["d_accuracy_vs_A"] = (met.oof_accuracy - met.loc[met.variant == "A", "oof_accuracy"].iat[0]).round(4)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    p(met.to_string(index=False))
    if abs(met.loc[met.variant == "A", "oof_macro_f1"].iat[0] - 0.3294) > 5e-5:
        p("  [WARN] reference A does not reproduce the committed LGBM-A 0.3294")

    # per-class
    pc_rows = []
    for v in VARIANTS:
        prec, rec, f1, sup = precision_recall_fscore_support(y, preds[v], labels=labels,
                                                             zero_division=0)
        pc_rows.append(pd.DataFrame({"variant": v, "class": classes, "n": sup,
                                     "precision": np.round(prec, 4), "recall": np.round(rec, 4),
                                     "f1": np.round(f1, 4)}))
    pc = pd.concat(pc_rows, ignore_index=True)
    a_ref = pc[pc.variant == "A"].set_index("class")
    pc["d_f1_vs_A"] = (pc.apply(lambda r: r["f1"] - a_ref.loc[r["class"], "f1"], axis=1)).round(4)
    pc["d_recall_vs_A"] = (pc.apply(lambda r: r["recall"] - a_ref.loc[r["class"], "recall"],
                                    axis=1)).round(4)
    pc.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    p("\n  per-class (F1 / recall, delta vs A):")
    p(pc.to_string(index=False))

    # per-fold
    frows = []
    for v in VARIANTS:
        for k in sorted(np.unique(folds)):
            m = folds == k
            frows.append(dict(variant=v, fold=int(k),
                              macro_f1=round(macro_f1(y[m], preds[v][m], labels), 4),
                              accuracy=round(float((preds[v][m] == y[m]).mean()), 4),
                              n=int(m.sum())))
    fdf = pd.DataFrame(frows)
    fdf.to_csv(FOLD_CSV, index=False, lineterminator="\n")
    p("\n  per-fold:")
    p(fdf.pivot(index="fold", columns="variant", values="macro_f1").to_string())
    p(fdf.pivot(index="fold", columns="variant", values="accuracy").to_string())

    # ---------------------------------------------------------------- 5. confusion
    banner("5. confusion — pairwise/rare classes and the anchor/wait/breakdown triangle")
    cms = {}
    for v in VARIANTS:
        cm = confusion_matrix(y, preds[v], labels=labels)
        cms[v] = cm
        pd.DataFrame(cm, index=[f"true:{c}" for c in classes],
                     columns=[f"pred:{c}" for c in classes]).to_csv(
            CONFUSION_CSV[v], lineterminator="\n")
    tri = ["at_anchor", "rendezvous_wait", "drifting_breakdown"]
    pair_rows = []
    for v in VARIANTS:
        cm = cms[v]
        for t in tri:
            for pr in tri:
                pair_rows.append(dict(variant=v, group="anchor_wait_breakdown", true=t,
                                      pred=pr, count=int(cm[cls_idx[t], cls_idx[pr]])))
        for c in ("fuel_transfer", "catch_transshipment", "rescue_assist", "identity_swap"):
            top = np.argsort(cm[cls_idx[c]])[::-1][:3]
            for j in top:
                pair_rows.append(dict(variant=v, group="rare_top3", true=c,
                                      pred=classes[j], count=int(cm[cls_idx[c], j])))
    pdf = pd.DataFrame(pair_rows)
    pdf.to_csv(PAIRWISE_CSV, index=False, lineterminator="\n")
    p(pdf[pdf.group == "anchor_wait_breakdown"].pivot_table(
        index=["true", "pred"], columns="variant", values="count").to_string())
    p("")
    p(pdf[pdf.group == "rare_top3"].pivot_table(
        index=["true", "pred"], columns="variant", values="count").to_string())

    # ---------------------------------------------------------------- 6. bootstrap
    banner(f"6. paired ship-level bootstrap ({N_BOOT} resamples, SEED={SEED}) on macro-F1 deltas")
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    boot = {v: np.empty(N_BOOT) for v in VARIANTS}
    for b in range(N_BOOT):
        s = rng.choice(idx, size=len(idx), replace=True)
        for v in VARIANTS:
            boot[v][b] = macro_f1(y[s], preds[v][s], labels)
    brows = []
    for lo_v, hi_v in (("B", "A"), ("C", "A"), ("C", "B")):
        d = boot[lo_v] - boot[hi_v]
        lo, hi = np.percentile(d, [2.5, 97.5])
        brows.append(dict(comparison=f"{lo_v}-{hi_v}", delta_mean=round(float(d.mean()), 4),
                          ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                          p_delta_le_0=round(float((d <= 0).mean()), 4), n_boot=N_BOOT))
    bdf = pd.DataFrame(brows)
    bdf.to_csv(BOOT_CSV, index=False, lineterminator="\n")
    p(bdf.to_string(index=False))

    # ---------------------------------------------------------------- 7. artifacts
    banner("7. artifacts (OOF probabilities; label-free features, TRAIN-only labels)")
    for v in VARIANTS:
        oof = pd.DataFrame({"ship_id": tr_ships.to_numpy(), "fold": folds, "y": y,
                            "pred": preds[v]})
        for j, c in enumerate(classes):
            oof[f"p_{c}"] = np.round(probs[v][:, j], 8)
        oof.to_parquet(OOF_PARQUET[v], index=False, compression="zstd")
        p(f"  {OOF_PARQUET[v].relative_to(REPO)}  shape={oof.shape}  md5={md5(OOF_PARQUET[v])}")

    # ---------------------------------------------------------------- 8. self-checks
    banner("8. self-checks")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(col_counts == {"A": 108, "B": 141, "C": 148},
        f"feature counts A/B/C = {col_counts} (expected 108/141/148)")
    chk(not sorted(set(drop1 + drop6) & set(keep1 + rel1 + keep6 + rel6)),
        "hard DROP guard: no DROP feature selected")
    for v in VARIANTS:
        P = probs[v]
        chk(abs(P.sum(axis=1) - 1.0).max() < 1e-5, f"variant {v}: OOF probabilities sum to 1")
    chk(len(y) == 25000, f"OOF covers all TRAIN ships: n={len(y)}")
    for k in sorted(np.unique(folds)):
        chk(bool((folds == k).any()), f"fold {k} has OOF rows")
    chk(len(tr_ships) == int(tr_mask.sum()), "OOF built from the TRAIN split only")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
