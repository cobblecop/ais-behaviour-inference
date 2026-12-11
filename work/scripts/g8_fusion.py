#!/usr/bin/env python
"""G8-FUSION — time-boxed tabular domain adaptation (no-adapt / CORAL / DANN) vs LGBM-A.

Small deterministic CPU MLP on FE1 (108 features, fold-relativised) + the 27 relativised
Group 8 primary columns (24 embeddings + 3 reconstruction errors). Trained on AS labels with
the C1 primary (and optionally region) folds; the BB pool (unlabelled + test, 40,000 ships)
contributes FEATURES ONLY as the unlabelled target domain.

Variants:
  mlp       : plain supervised MLP, class-balanced CE
  coral     : + CORAL second-order (covariance) alignment loss on the penultimate layer
  dann      : + DANN domain classifier through a gradient-reversal layer

LABEL DISCIPLINE: train_labels.csv is read ONLY as the target of the AS training folds and as
the evaluation reference. The BB pool is used label-free (feature-only, transductive); its
`split`/`domain` keys are never model inputs. No test label exists or is read, no
sample_submission / leaderboard / external data / token. No per-class thresholds: argmax.

Run (repo root, pinned env):
  uv run work/scripts/g8_fusion.py                        # primary folds (default)
  uv run work/scripts/g8_fusion.py --fold-sets primary,region
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_recall_fscore_support, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
VARIANTS = ("mlp", "coral", "dann")
G8_SUFFIX = "_g8rel"

FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
FE1_MANIFEST = FEAT / "fe1_feature_manifest.csv"
G8_PARQUET = FEAT / "fe_group8.parquet"

METRICS_CSV = OUT / "g8_fusion_metrics.csv"
PER_CLASS_CSV = OUT / "g8_fusion_per_class.csv"
FOLD_CSV = OUT / "g8_fusion_fold_metrics.csv"
DOMAIN_CSV = OUT / "g8_fusion_domain.csv"
BOOT_CSV = OUT / "g8_fusion_bootstrap.csv"
LOG_PATH = OUT / "g8_fusion_output.txt"

CFG = dict(hidden=(64, 32), dropout=0.2, lr=1e-3, weight_decay=1e-4, batch=512,
           max_epochs=60, patience=10, coral_weight=1.0, dann_max=0.5)
N_DOMAIN_SAMPLE = 5000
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


class _GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lam):
        ctx.lam = lam
        return x.view_as(x)

    @staticmethod
    def backward(ctx, g):
        return -ctx.lam * g, None


class Net(nn.Module):
    """Small CPU MLP: categorical embeddings + a 2-layer numeric trunk, 64 -> 32."""

    def __init__(self, n_num: int, cards: list[int], n_class: int):
        super().__init__()
        self.embs = nn.ModuleList([nn.Embedding(c, min(8, int(np.ceil(np.sqrt(c)))))
                                   for c in cards])
        emb_dim = sum(e.embedding_dim for e in self.embs)
        self.trunk = nn.Sequential(
            nn.Linear(n_num + emb_dim, CFG["hidden"][0]), nn.ReLU(),
            nn.Dropout(CFG["dropout"]),
            nn.Linear(CFG["hidden"][0], CFG["hidden"][1]), nn.ReLU())
        self.cls = nn.Linear(CFG["hidden"][1], n_class)
        self.dom = nn.Linear(CFG["hidden"][1], 2)

    def feats(self, xn, xc):
        parts = [xn] + [e(xc[:, j]) for j, e in enumerate(self.embs)]
        return self.trunk(torch.cat(parts, dim=1))

    def forward(self, xn, xc):
        return self.cls(self.feats(xn, xc))


def coral_loss(zs, zt):
    d = zs.shape[1]
    zs = zs - zs.mean(dim=0, keepdim=True)
    zt = zt - zt.mean(dim=0, keepdim=True)
    cs = zs.t() @ zs / max(zs.shape[0] - 1, 1)
    ct = zt.t() @ zt / max(zt.shape[0] - 1, 1)
    return torch.sum((cs - ct) ** 2) / (4.0 * d * d)


def dann_lambda(progress: float) -> float:
    return float(CFG["dann_max"] * (2.0 / (1.0 + np.exp(-10.0 * progress)) - 1.0))


def check_determinism():
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    torch.manual_seed(SEED)


def train_one(xn_tr, xc_tr, y_tr, w_tr, xn_va, xc_va, y_val, xn_bb, xc_bb, variant,
              n_class):
    """Train one fold. Returns (model, best_epoch). Val macro-F1 picks the best epoch."""
    net = Net(xn_tr.shape[1], [int(xc_tr[:, j].max()) + 1 for j in range(xc_tr.shape[1])],
              n_class)
    opt = torch.optim.Adam(net.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    g = torch.Generator().manual_seed(SEED)
    n = len(xn_tr)
    best = (-1.0, 0, None)
    bad = 0
    for epoch in range(1, CFG["max_epochs"] + 1):
        net.train()
        perm = torch.randperm(n, generator=g)
        for b in range(0, n, CFG["batch"]):
            sel = perm[b:b + CFG["batch"]]
            if len(sel) < 2:
                continue
            xb, cb, yb, wb = xn_tr[sel], xc_tr[sel], y_tr[sel], w_tr[sel]
            # class-balanced CE: each sample carries its class weight
            loss = (F.cross_entropy(net(xb, cb), yb, reduction="none") * wb).mean()
            if variant in ("coral", "dann"):
                tb = torch.randint(0, len(xn_bb), (len(sel),), generator=g)
                zb = net.feats(xn_bb[tb], xc_bb[tb])
                ft = net.feats(xb, cb)
                if variant == "coral":
                    loss = loss + CFG["coral_weight"] * coral_loss(ft, zb)
                else:
                    lam = dann_lambda((epoch - 1) / max(CFG["max_epochs"] - 1, 1))
                    z = torch.cat([ft, zb], dim=0)
                    dl = net.dom(_GradReverse.apply(z, lam))
                    dy = torch.cat([torch.zeros(len(ft), dtype=torch.long),
                                    torch.ones(len(zb), dtype=torch.long)])
                    loss = loss + F.cross_entropy(dl, dy)
            opt.zero_grad()
            loss.backward()
            opt.step()
        net.eval()
        with torch.no_grad():
            pred = net(xn_va, xc_va).argmax(dim=1).numpy()
        vf1 = macro_f1(y_val, pred, list(range(n_class)))
        if vf1 > best[0] + 1e-6:
            best = (vf1, epoch, {k: v.clone() for k, v in net.state_dict().items()})
            bad = 0
        else:
            bad += 1
            if bad >= CFG["patience"]:
                break
    net.load_state_dict(best[2])
    net.eval()
    return net, best[1]


def domain_auc(z_as, z_bb, seed):
    """Label-free AS-vs-BB separability of the learned (penultimate) features."""
    rng = np.random.default_rng(seed)
    n = min(N_DOMAIN_SAMPLE, len(z_as), len(z_bb))
    a = rng.choice(len(z_as), n, replace=False)
    b = rng.choice(len(z_bb), n, replace=False)
    X = np.vstack([z_as[a], z_bb[b]])
    yd = np.r_[np.zeros(n), np.ones(n)]
    skf = StratifiedKFold(3, shuffle=True, random_state=seed)
    pr = cross_val_predict(LogisticRegression(max_iter=1000), X, yd, cv=skf,
                           method="predict_proba")[:, 1]
    return float(roc_auc_score(yd, pr))


def model_inputs(fold_set: str, folds: np.ndarray, k: int, fe1, g8t, base, raw, g8_al,
                 keep1, rel1, g8_cols, domain, tr_idx_all, tr_ships):
    """Assemble fold-specific numeric/categorical matrices (label-free statistics)."""
    va_idx = np.where(folds == k)[0]
    trn_idx = np.where(folds != k)[0]
    as_train = np.zeros(len(base), dtype=bool)
    as_train[tr_idx_all[trn_idx]] = True
    x_rel1 = fe1.fold_relativise(raw, as_train, rel1, domain)
    fold_series = pd.Series(folds, index=tr_ships.to_numpy())
    g8_rel = g8t.relativise_group8(g8_al, fold_series, method="rank")
    X = pd.concat([base[keep1].reset_index(drop=True), x_rel1[rel1].reset_index(drop=True),
                   g8_rel[g8_cols].reset_index(drop=True)], axis=1)
    cats = [c for c in ("vessel_type_code", "flag_code") if c in X.columns]
    nums = [c for c in X.columns if c not in cats]
    Xn = X[nums].astype(float).copy()
    Xc = X[cats].copy()
    return Xn, Xc, cats, nums, trn_idx, va_idx


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold-sets", default="primary",
                    help="comma list of C1 fold sets (primary[,region[,temporal]])")
    ap.add_argument("--max-epochs", type=int, default=CFG["max_epochs"],
                    help="upper bound on epochs (smoke runs only; default from CFG)")
    args = ap.parse_args(argv)
    CFG["max_epochs"] = args.max_epochs
    fold_sets = [s.strip() for s in args.fold_sets.split(",") if s.strip()]
    for fs in fold_sets:
        if fs not in ("primary", "region", "temporal"):
            raise SystemExit(f"unknown fold set {fs}")

    OUT.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    check_determinism()
    banner("G8-FUSION — tabular CORAL/DANN on FE1 + relativised Group 8 (SEED=%d)" % SEED)
    p(f"repo  : {REPO}")
    p(f"config: {CFG}")
    p(f"folds : {fold_sets} (C1 files consumed verbatim; no random CV)")
    p("labels: train_labels.csv TARGET + evaluation reference only (TRAIN ships, 25,000)")

    base_mod = load_module("baseline_mod", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = base_mod.load_fe1_module()
    g8t = load_module("g8_transform", REPO / "work" / "scripts" / "group8_transform.py")

    man1 = pd.read_csv(FE1_MANIFEST)
    keep1 = man1.loc[man1.decision == "KEEP", "feature"].tolist()
    rel1 = man1.loc[man1.decision == "RELATIVISE", "feature"].tolist()
    g8_cols = [c + g8t.SUFFIX for c in g8t.RELATIVISE_ALL_COLS]

    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    g8 = pd.read_parquet(G8_PARQUET)
    g8_al = g8.set_index("ship_id").reindex(base["ship_id"]).reset_index()
    if len(g8_al) != len(base) or g8_al["ship_id"].isna().any():
        raise RuntimeError("Group 8 alignment on ship_id failed")
    domain = base["domain"].to_numpy()          # int 0=AS, 1=BB
    tr_mask = (base["split"] == "train").to_numpy()
    bb_mask = domain == 1
    tr_idx_all = np.where(tr_mask)[0]
    tr_ships = base.loc[tr_mask, "ship_id"].reset_index(drop=True)

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    labels = list(range(len(classes)))
    y = tr_ships.to_frame("ship_id").merge(lab, on="ship_id", how="left")["label"]
    if y.isna().any():
        raise RuntimeError("train labels missing")
    y = y.map(cls_idx).to_numpy()
    p(f"  AS train={len(y)}  BB target pool={int(bb_mask.sum())}  features="
      f"{len(keep1)} KEEP + {len(rel1)} REL + {len(g8_cols)} G8 = "
      f"{len(keep1) + len(rel1) + len(g8_cols)}")

    # LGBM-A reference (Stage 1 artifacts; falls back to the committed 0.3294 on primary)
    ref_metrics = pd.read_csv(METRICS_CSV) if METRICS_CSV.exists() else None

    rows, pc_rows, fold_rows, dom_rows, oof_store = [], [], [], [], {}
    for fs in fold_sets:
        fm = pd.read_csv(OUT / f"c1_folds_{fs}.csv").set_index("ship_id")["fold"]
        folds = tr_ships.map(fm).to_numpy()
        if np.isnan(folds.astype(float)).any():
            raise RuntimeError(f"{fs}: missing fold assignments")
        folds = folds.astype(int)
        probs = {v: np.zeros((len(y), len(classes))) for v in VARIANTS}

        for k in sorted(np.unique(folds)):
            Xn, Xc, cats, nums, trn_idx, va_idx = model_inputs(
                fs, folds, k, fe1, g8t, base, raw, g8_al, keep1, rel1, g8_cols,
                domain, tr_idx_all, tr_ships)
            # label-free preprocessing fitted on this fold's AS TRAIN ships only
            med = Xn.iloc[tr_idx_all[trn_idx]].median(numeric_only=True)
            Xn = Xn.fillna(med)
            mu = Xn.iloc[tr_idx_all[trn_idx]].mean()
            sd = Xn.iloc[tr_idx_all[trn_idx]].std().replace(0, 1.0)
            Xn = (Xn - mu) / sd
            # categorical codes: deterministic union vocabulary (labels never involved)
            cat_codes = []
            for c in cats:
                vals = np.sort(pd.unique(Xc[c].astype(str)))
                mapping = {v: i for i, v in enumerate(vals)}
                cat_codes.append(Xc[c].astype(str).map(mapping).to_numpy(np.int64))
            Xcoded = np.stack(cat_codes, axis=1) if cat_codes else np.zeros((len(Xn), 0),
                                                                            np.int64)

            def tens(rows_local):
                return (torch.tensor(Xn.iloc[rows_local].to_numpy(np.float32)),
                        torch.tensor(Xcoded[rows_local]))

            xn_tr, xc_tr = tens(tr_idx_all[trn_idx])
            xn_va, xc_va = tens(tr_idx_all[va_idx])
            xn_bb, xc_bb = tens(np.where(bb_mask)[0])
            y_val = y[va_idx]
            y_tr = torch.tensor(y[trn_idx], dtype=torch.long)
            w_tr = torch.tensor(base_mod.balanced_weights(y[trn_idx]), dtype=torch.float32)

            for v in VARIANTS:
                torch.manual_seed(SEED + 1000 * k)     # one seed per (fold, variant family)
                net, best_ep = train_one(xn_tr, xc_tr, y_tr, w_tr, xn_va, xc_va, y_val,
                                         xn_bb, xc_bb, v, len(classes))
                with torch.no_grad():
                    probs[v][va_idx] = F.softmax(net(xn_va, xc_va), dim=1).numpy()
                    z_as = net.feats(xn_va, xc_va).numpy()
                    z_bb = net.feats(xn_bb, xc_bb).numpy()
                    bb_prob = F.softmax(net(xn_bb, xc_bb), dim=1)
                    bb_conf = float(bb_prob.max(dim=1).values.mean())
                    bb_ent = float(-(bb_prob * torch.log(bb_prob + 1e-12)).sum(dim=1).mean())
                dauc = domain_auc(z_as, z_bb, SEED + k)
                dom_rows.append(dict(fold_set=fs, variant=v, fold=int(k), domain_auc=round(dauc, 4),
                                     bb_conf_mean=round(bb_conf, 4),
                                     bb_entropy_mean=round(bb_ent, 4), best_epoch=int(best_ep)))
            p(f"  {fs:8s} fold {k}: trained {VARIANTS} "
              f"(val macro-F1: " + ", ".join(
                  f"{v}={macro_f1(y_val, probs[v][va_idx].argmax(1), labels):.4f}"
                  for v in VARIANTS) + ")")

        # ------------------------------------------------------------ metrics
        for v in VARIANTS:
            pred = probs[v].argmax(axis=1)
            rows.append(dict(fold_set=fs, variant=v,
                             oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                             oof_top1=round(float((pred == y).mean()), 4), n=len(y),
                             n_features=len(nums) + len(cats)))
            prec, rec, f1, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                                 zero_division=0)
            pc_rows.append(pd.DataFrame({"fold_set": fs, "variant": v, "class": classes,
                                         "n": sup, "precision": np.round(prec, 4),
                                         "recall": np.round(rec, 4), "f1": np.round(f1, 4)}))
            for k in sorted(np.unique(folds)):
                m = folds == k
                fold_rows.append(dict(fold_set=fs, variant=v, fold=int(k),
                                      macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                      top1=round(float((pred[m] == y[m]).mean()), 4),
                                      n=int(m.sum())))
            oof_store[(fs, v)] = (pred, probs[v])

        # LGBM-A reference for the same fold set (Stage 1 OOF if available)
        ref_pred = None
        ref_file = OUT / f"g8_oof_{fs}_a.parquet"
        if ref_file.exists():
            ref_pred = pd.read_parquet(ref_file)["pred"].to_numpy()
            ref_val = round(macro_f1(y, ref_pred, labels), 4)
        elif ref_metrics is not None and (ref_metrics.fold_set == fs).any():
            ref_val = float(ref_metrics.loc[(ref_metrics.fold_set == fs)
                                            & (ref_metrics.variant == "A"),
                                            "oof_macro_f1"].iat[0])
        else:
            ref_val = 0.3294
        rows.append(dict(fold_set=fs, variant="lgbm_a", oof_macro_f1=ref_val,
                         oof_top1=np.nan, n=len(y), n_features=len(keep1) + len(rel1)))

    met = pd.DataFrame(rows)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    pc = pd.concat(pc_rows, ignore_index=True) if pc_rows else pd.DataFrame()
    pc.to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    fdf = pd.DataFrame(fold_rows)
    fdf.to_csv(FOLD_CSV, index=False, lineterminator="\n")
    dom = pd.DataFrame(dom_rows)
    dom.to_csv(DOMAIN_CSV, index=False, lineterminator="\n")

    banner("results — AS OOD OOF macro-F1 per fold set")
    p(met.to_string(index=False))
    p("\n  per-fold macro-F1:")
    p(fdf.pivot_table(index=["fold_set", "fold"], columns="variant",
                      values="macro_f1").to_string())
    p("\n  domain diagnostic (label-free):")
    p(dom.groupby(["fold_set", "variant"])[["domain_auc", "bb_conf_mean",
                                            "bb_entropy_mean", "best_epoch"]]
      .mean().round(4).to_string())

    # paired bootstrap vs LGBM-A (Stage 1 OOF preds) where available
    banner(f"paired ship-level bootstrap vs LGBM-A ({N_BOOT} resamples, SEED={SEED})")
    rng = np.random.default_rng(SEED)
    idx = np.arange(len(y))
    brows = []
    for fs in fold_sets:
        ref_file = OUT / f"g8_oof_{fs}_a.parquet"
        if not ref_file.exists():
            p(f"  {fs}: no Stage 1 LGBM-A OOF file; bootstrap skipped")
            continue
        ref_pred = pd.read_parquet(ref_file)["pred"].to_numpy()
        boot_ref = np.empty(N_BOOT)
        boot_v = {v: np.empty(N_BOOT) for v in VARIANTS}
        preds = {v: oof_store[(fs, v)][0] for v in VARIANTS}
        for b in range(N_BOOT):
            s = rng.choice(idx, size=len(idx), replace=True)
            boot_ref[b] = macro_f1(y[s], ref_pred[s], labels)
            for v in VARIANTS:
                boot_v[v][b] = macro_f1(y[s], preds[v][s], labels)
        for v in VARIANTS:
            d = boot_v[v] - boot_ref
            lo, hi = np.percentile(d, [2.5, 97.5])
            brows.append(dict(fold_set=fs, comparison=f"{v}-lgbm_a",
                              delta_mean=round(float(d.mean()), 4),
                              ci_lo=round(float(lo), 4), ci_hi=round(float(hi), 4),
                              p_delta_le_0=round(float((d <= 0).mean()), 4), n_boot=N_BOOT))
    if brows:
        bdf = pd.DataFrame(brows)
        bdf.to_csv(BOOT_CSV, index=False, lineterminator="\n")
        p(bdf.to_string(index=False))

    elapsed = time.monotonic() - t0
    p(f"\ncompute: {elapsed:.1f} s wall on CPU (torch threads=1)")

    # self-checks
    banner("self-checks")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(len(y) == 25000, f"AS training rows = {len(y)}")
    chk(int(bb_mask.sum()) == 40000, f"BB unlabelled target pool = {int(bb_mask.sum())}")
    for fs in fold_sets:
        for v in VARIANTS:
            P = oof_store[(fs, v)][1]
            chk(abs(P.sum(axis=1) - 1.0).max() < 1e-5, f"{fs}/{v}: probabilities sum to 1")
    chk(not ({"split", "domain"} & (set(keep1) | set(rel1) | set(g8_cols))),
        "split/domain are never model inputs")
    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
