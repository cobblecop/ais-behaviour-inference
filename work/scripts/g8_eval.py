#!/usr/bin/env python
"""G8-EVAL — does the relativised Group 8 block add OOD value to LGBM-A?

Variants (folds, seed, model, weights identical; only the feature matrix changes):
  A  FE1 only           : 53 KEEP + 55 REL via fe1.fold_relativise()          (108 cols)
  B  A + Group 8        : + 35 columns from relativise_group8(): 24 emb + 3 recon
                          (RELATIVISE_ALL) and 7 ptype + type_discrepancy (AUXILIARY,
                          clipped to [0,1] then per-sea/per-fold rank)          (143 cols)

OOD evaluation on THREE C1 fold sets, consumed verbatim and never random CV:
  primary  (c1_folds_primary.csv, 5-fold ship SGKF with encounter components)
  region   (c1_folds_region.csv, leave-one-region-out k=5)
  temporal (c1_folds_temporal.csv, 2-fold train / holdout)

LABEL DISCIPLINE: train_labels.csv is read ONLY as the target of the OOF fits and the
evaluation reference for the 25,000 TRAIN ships. No label-derived feature, prior or threshold;
`split`/`domain` never enter the model matrices (only the label-free relativisation keys).
No test label, no sample_submission, no leaderboard, no external data, no token.

Run (repo root, pinned env):
  uv run work/scripts/g8_eval.py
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
VARIANTS = ("A", "B")
FOLD_SETS = ("primary", "region", "temporal")
G8_SUFFIX = "_g8rel"

FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"
G8_PARQUET = FEAT / "fe_group8.parquet"

METRICS_CSV = OUT / "g8_eval_metrics.csv"
PER_CLASS_CSV = OUT / "g8_eval_per_class.csv"
FOLD_CSV = OUT / "g8_eval_fold_metrics.csv"
BOOT_CSV = OUT / "g8_eval_bootstrap.csv"
CONFUSION_CSV = OUT / "g8_confusion_all.csv"
OOF_PARQUET = {(fs, v): OUT / f"g8_oof_{fs}_{v.lower()}.parquet"
               for fs in FOLD_SETS for v in VARIANTS}
LOG_PATH = OUT / "g8_eval_output.txt"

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


def macro_f1(y, pred, labels) -> float:
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def md5(path: Path) -> str:
    return hashlib.md5(path.read_bytes()).hexdigest()


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    banner("G8-EVAL — Group 8 OOD value on LGBM-A (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only")
    p("        (no label-derived feature, no prior, no threshold, no leaderboard, no token)")

    base_mod = load_module("baseline_mod", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = base_mod.load_fe1_module()
    g8t = load_module("g8_transform", REPO / "work" / "scripts" / "group8_transform.py")

    # ---------------------------------------------------------------- 1. feature sets
    banner("1. feature sets (FE1 gate + Group 8 relativised contract, DROP never)")
    man1 = pd.read_csv(FE1_MANIFEST)
    keep1 = man1.loc[man1.decision == "KEEP", "feature"].tolist()
    rel1 = man1.loc[man1.decision == "RELATIVISE", "feature"].tolist()
    drop1 = man1.loc[man1.decision == "DROP", "feature"].tolist()

    g8_feat = g8t.RELATIVISE_ALL_COLS + g8t.AUX_COLS
    g8_cols = [c + g8t.SUFFIX for c in g8_feat]  # 35 _g8rel names

    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    g8 = pd.read_parquet(G8_PARQUET)

    missing = ([c for c in keep1 if c not in base.columns]
               + [c for c in rel1 if c not in raw.columns]
               + [c for c in g8_feat if c not in g8.columns])
    if missing:
        raise RuntimeError(f"missing features: {missing}")
    p(f"  FE1 : KEEP={len(keep1)} REL={len(rel1)} DROP={len(drop1)} -> {len(keep1) + len(rel1)}")
    p(f"  G8  : RELATIVISE_ALL={len(g8t.RELATIVISE_ALL_COLS)} (24 emb + 3 recon), "
      f"AUXILIARY={len(g8t.AUX_COLS)} (7 ptype + discrepancy) -> {len(g8_cols)} relativised")
    p(f"  G8 source rows={len(g8)} (AS={int((g8['domain'] == 'AS').sum())}, "
      f"BB={int((g8['domain'] == 'BB').sum())}); split/domain never model inputs")

    g8_al = g8.set_index("ship_id").reindex(base["ship_id"]).reset_index()
    if len(g8_al) != len(base) or g8_al["ship_id"].isna().any():
        raise RuntimeError("Group 8 alignment on ship_id failed")
    # FE1 carries domain as int (0=AS, 1=BB); the Group 8 block carries the string sea key.
    g8_domain_int = (g8_al["domain"].to_numpy() == "BB").astype(int)  # AS->0, BB->1
    if not np.array_equal(g8_domain_int, base["domain"].to_numpy()):
        raise RuntimeError("Group 8 domain disagrees with FE1 after alignment")
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    tr_idx_all = np.where(tr_mask)[0]
    tr_ships = base.loc[tr_mask, "ship_id"].reset_index(drop=True)
    p(f"  aligned Group 8 rows={len(g8_al)} (train={len(tr_ships)})")

    # ---------------------------------------------------------------- 2. labels
    banner("2. target (TRAIN ships only) and C1 fold sets (consumed verbatim)")
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = tr_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y.isna().any():
        raise RuntimeError("train labels missing for some train ships")
    y = y.map(cls_idx).to_numpy()
    labels = list(range(len(classes)))
    p(f"  n_train={len(y)} classes={len(classes)}; label counts: "
      + ", ".join(f"{c}={int((y == i).sum())}" for c, i in
                  sorted(cls_idx.items(), key=lambda kv: -int((y == kv[1]).sum()))))
    fold_maps = {}
    for fs in FOLD_SETS:
        fm = pd.read_csv(OUT / f"c1_folds_{fs}.csv").set_index("ship_id")["fold"]
        folds = tr_ships.map(fm).to_numpy()
        if np.isnan(folds.astype(float)).any():
            raise RuntimeError(f"{fs}: some train ships have no fold assignment")
        fold_maps[fs] = folds.astype(int)
        p(f"  {fs:8s}: " + ", ".join(f"{k}={int((folds == k).sum())}"
                                     for k in sorted(np.unique(folds))))
    p("  grouping: ship-level outer folds; encounter components kept together by C1 "
      "(pairwise/encounter labels never used; partner labels never read)")

    # ---------------------------------------------------------------- 3. OOF loop
    banner("3. OOF predictions on every C1 fold set (LGBM-A path, identical A/B hyperparameters)")
    probs = {(fs, v): np.zeros((len(y), len(classes))) for fs in FOLD_SETS for v in VARIANTS}
    col_counts = {}
    for fs in FOLD_SETS:
        folds = fold_maps[fs]
        for k in sorted(np.unique(folds)):
            va_idx = np.where(folds == k)[0]
            trn_idx = np.where(folds != k)[0]
            as_train = np.zeros(len(base), dtype=bool)
            as_train[tr_idx_all[trn_idx]] = True

            x_rel1 = fe1.fold_relativise(raw, as_train, rel1, domain)
            x_a = pd.concat([base[keep1].reset_index(drop=True),
                             x_rel1.loc[:, rel1].reset_index(drop=True)], axis=1)

            # Group 8: per-sea / per-fold relativisation with the SAME outer split. AS
            # reference = this fold's training AS ships (own fold never contributes); BB
            # reference = the whole label-free unlabelled+test pool.
            fold_series = pd.Series(folds, index=tr_ships.to_numpy())
            g8_rel = g8t.relativise_group8(g8_al, fold_series, method="rank")
            g8_model = g8_rel[g8_cols].reset_index(drop=True)
            x_b = pd.concat([x_a, g8_model], axis=1)

            frames = {"A": x_a, "B": x_b}
            if not col_counts:
                col_counts = {v: len(frames[v].columns) for v in VARIANTS}
                p("  feature counts: " + ", ".join(f"{v}={col_counts[v]}" for v in VARIANTS))
            for v in VARIANTS:
                X = frames[v]
                Xtr, Xva = base_mod.as_categorical(X.iloc[tr_idx_all[trn_idx]],
                                                   X.iloc[tr_idx_all[va_idx]])
                ytr = y[trn_idx]
                wtr = base_mod.balanced_weights(ytr)
                clf = base_mod.fit_lgb(Xtr, ytr, wtr, len(classes), leaves=15, lr=0.10, ff=0.8,
                                       subsample=0.9, min_child=20, max_bin=255)
                pr = clf.predict_proba(Xva)
                if pr.shape[1] != len(classes):
                    raise RuntimeError(f"{fs} fold {k} {v}: predict_proba {pr.shape}")
                probs[(fs, v)][va_idx] = pr
            p(f"  {fs:8s} fold {k}: n_train={len(trn_idx)} n_val={len(va_idx)} A/B done")

    # ---------------------------------------------------------------- 4. OOF metrics
    banner("4. OOF metrics per fold set (macro-F1 is the decision metric; argmax)")
    rows, preds = [], {}
    for fs in FOLD_SETS:
        a_f1 = macro_f1(y, probs[(fs, "A")].argmax(axis=1), labels)
        for v in VARIANTS:
            pred = probs[(fs, v)].argmax(axis=1)
            preds[(fs, v)] = pred
            rows.append(dict(fold_set=fs, variant=v,
                             oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                             oof_top1=round(float((pred == y).mean()), 4),
                             n=len(y), n_features=col_counts[v]))
    met = pd.DataFrame(rows)
    for fs in FOLD_SETS:
        delta = (met.loc[(met.fold_set == fs) & (met.variant == "B"), "oof_macro_f1"].iat[0]
                 - met.loc[(met.fold_set == fs) & (met.variant == "A"), "oof_macro_f1"].iat[0])
        met.loc[met.fold_set == fs, "d_macro_f1_B_minus_A"] = round(float(delta), 4)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    p(met.to_string(index=False))
    a_primary = met.loc[(met.fold_set == "primary") & (met.variant == "A"), "oof_macro_f1"].iat[0]
    if abs(a_primary - 0.3294) > 5e-5:
        p(f"  [WARN] primary A = {a_primary} does not reproduce committed LGBM-A 0.3294")

    # per-class (pooled over each fold set)
    pc_rows = []
    for fs in FOLD_SETS:
        for v in VARIANTS:
            prec, rec, f1, sup = precision_recall_fscore_support(
                y, preds[(fs, v)], labels=labels, zero_division=0)
            pc_rows.append(pd.DataFrame({"fold_set": fs, "variant": v, "class": classes,
                                         "n": sup, "precision": np.round(prec, 4),
                                         "recall": np.round(rec, 4), "f1": np.round(f1, 4)}))
    pc = pd.concat(pc_rows, ignore_index=True)
    a_ref = pc[pc.variant == "A"].set_index(["fold_set", "class"])
    pc["d_f1_vs_A"] = np.round(
        pc.apply(lambda r: r["f1"] - a_ref.loc[(r["fold_set"], r["class"]), "f1"], axis=1), 4)
    pc["d_recall_vs_A"] = np.round(
        pc.apply(lambda r: r["recall"] - a_ref.loc[(r["fold_set"], r["class"]), "recall"],
                 axis=1), 4)
    pc.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    p("\n  per-class F1 delta (B - A) by fold set:")
    p(pc[pc.variant == "B"].pivot(index="class", columns="fold_set",
                                  values="d_f1_vs_A").to_string())

    # per-fold
    frows = []
    for fs in FOLD_SETS:
        folds = fold_maps[fs]
        for v in VARIANTS:
            for k in sorted(np.unique(folds)):
                m = folds == k
                frows.append(dict(fold_set=fs, variant=v, fold=int(k),
                                  macro_f1=round(macro_f1(y[m], preds[(fs, v)][m], labels), 4),
                                  top1=round(float((preds[(fs, v)][m] == y[m]).mean()), 4),
                                  n=int(m.sum())))
    fdf = pd.DataFrame(frows)
    fdf.to_csv(FOLD_CSV, index=False, lineterminator="\n")
    p("\n  per-fold macro-F1:")
    p(fdf.pivot_table(index=["fold_set", "fold"], columns="variant",
                      values="macro_f1").to_string())

    # pooled confusion per fold set (variant B; A kept alongside in the CSV)
    banner("5. confusion by fold set (variant B; A in the same long CSV)")
    crows = []
    for fs in FOLD_SETS:
        for v in VARIANTS:
            cm = confusion_matrix(y, preds[(fs, v)], labels=labels)
            for i, t in enumerate(classes):
                for j, pr in enumerate(classes):
                    crows.append(dict(fold_set=fs, variant=v, true=t, pred=pr, count=int(cm[i, j])))
    pd.DataFrame(crows).to_csv(CONFUSION_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 6. bootstrap
    banner(f"6. paired ship-level bootstrap ({N_BOOT} resamples, SEED={SEED}) on macro-F1 delta")
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    brows = []
    for fs in FOLD_SETS:
        boot = {v: np.empty(N_BOOT) for v in VARIANTS}
        for b in range(N_BOOT):
            s = rng.choice(idx, size=len(idx), replace=True)
            for v in VARIANTS:
                boot[v][b] = macro_f1(y[s], preds[(fs, v)][s], labels)
        d = boot["B"] - boot["A"]
        lo, hi = np.percentile(d, [2.5, 97.5])
        brows.append(dict(fold_set=fs, comparison="B-A", delta_mean=round(float(d.mean()), 4),
                          ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                          p_delta_le_0=round(float((d <= 0).mean()), 4), n_boot=N_BOOT))
    bdf = pd.DataFrame(brows)
    bdf.to_csv(BOOT_CSV, index=False, lineterminator="\n")
    p(bdf.to_string(index=False))

    # ---------------------------------------------------------------- 7. artifacts
    banner("7. artifacts (OOF probabilities; label-free features, TRAIN-only labels)")
    for fs in FOLD_SETS:
        folds = fold_maps[fs]
        for v in VARIANTS:
            oof = pd.DataFrame({"ship_id": tr_ships.to_numpy(), "fold": folds, "y": y,
                                "pred": preds[(fs, v)]})
            for j, c in enumerate(classes):
                oof[f"p_{c}"] = np.round(probs[(fs, v)][:, j], 8)
            oof.to_parquet(OOF_PARQUET[(fs, v)], index=False, compression="zstd")
            p(f"  {OOF_PARQUET[(fs, v)].relative_to(REPO)}  shape={oof.shape}  "
              f"md5={md5(OOF_PARQUET[(fs, v)])}")

    # ---------------------------------------------------------------- 8. self-checks
    banner("8. self-checks")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(col_counts == {"A": 108, "B": 143}, f"feature counts A/B = {col_counts} (expected 108/143)")
    chk(not set(g8_cols) & set(keep1 + rel1), "no Group 8 column shadowing an FE1 column")
    chk(not ({"split", "domain"} & set(g8_cols)), "split/domain are not model inputs")
    chk(not sorted(set(drop1) & set(keep1 + rel1)), "hard DROP guard: no FE1 DROP selected")
    for fs in FOLD_SETS:
        for v in VARIANTS:
            P = probs[(fs, v)]
            chk(abs(P.sum(axis=1) - 1.0).max() < 1e-5, f"{fs}/{v}: probabilities sum to 1")
    chk(len(y) == 25000, f"OOF covers all TRAIN ships: n={len(y)}")

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
