#!/usr/bin/env python
"""CONFLEARN — OOF Confident Learning noise cleaning + nested evaluation (Section 5 input).

*** LABEL DISCIPLINE (W-CL-1): train_labels.csv is read ONLY as the supervised target and the
    evaluation reference for TRAIN ships. Cleaning touches TRAIN TARGETS ONLY - it never creates
    a feature, never touches test/unlabelled ships, and the likely-mislabel table is diagnostic
    only (never imported as a feature, never used to hand-label test ships). No
    sample_submission label, no leaderboard, no external data, no token. No submission change. ***

Method (Cleanlab-style confident learning, implemented here on the FROZEN soft-vote ensemble OOF
probabilities work/reports/ensemble_oof_probs.parquet):
  - per-class self-confidence thresholds  t[j] = mean P[i, j] over rows labelled j;
  - confident joint C[given, confident] over rows whose argmax among classes meeting its
    threshold is not the given label; class-conditional noise rates from the off-diagonal;
  - per-sample label quality q_i = P[i, y_i] (self-confidence);
  - RARE-CLASS PROTECTION: identity_swap (78) and rescue_assist (97) - and any class with < 150
    examples - are flagged for diagnostics but NEVER deleted and NEVER downweighted (the
    conservative rare-class-safe reading of the spec; a waiver would be needed to touch them);
  - non-protected deletion is capped at <= 15% of the given class, most-confident conflicts first.

Nested evaluation (E2): for each outer C1 fold k, CL is estimated from the OTHER folds' OOF
probabilities + labels only; the training folds are cleaned/downweighted accordingly; the SAME
recipe as the frozen base is retrained (LGBM-A for the variant screen, the full 3-member soft-vote
ensemble for the confirm stage) and evaluated on fold k's ORIGINAL labels. The baseline variant is
re-derived inside the same loop and asserted against the frozen parquet.

Variants: V0 baseline (no cleaning) / V1 hard deletion (rare-class-safe, <= 15% per class) /
V2 soft conflict weight (flagged rows get w = q_i, everyone else 1) / V3 soft global quality
weight (w = q_i clipped to >= 0.05 for all non-protected rows). Selection on nested OOF macro-F1
only; the clean-subset metric (fixed mask from the frozen members' agreement + p >= 0.7) is
DIAGNOSTIC and never used for selection.

Run (repo root, pinned env):  uv run work/scripts/conflearn.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

ENS_OOF = OUT / "ensemble_oof_probs.parquet"
ENS_MEMBER_OOF = OUT / "ensemble_member_oof.parquet"
FOLDS = OUT / "c1_folds_primary.csv"

DIAG_CSV = OUT / "conflearn_diagnostics.csv"        # confident joint + noise rates (tracked)
MISLABEL_CSV = OUT / "conflearn_likely_mislabels.csv"  # train-only, W-CL-1 waiver (tracked)
VARIANTS_CSV = OUT / "conflearn_variants.csv"       # nested metrics per variant (tracked)
PER_CLASS_CSV = OUT / "conflearn_per_class.csv"     # tracked
FOLD_CSV = OUT / "conflearn_fold_metrics.csv"       # tracked
BOOT_CSV = OUT / "conflearn_bootstrap.csv"          # tracked
CLEAN_CSV = OUT / "conflearn_cleaned_labels.csv"    # cleaned labels/weights artifact (tracked)
CHOSEN_OOF = OUT / "conflearn_oof_probs.parquet"        # gitignored (regenerable)
CHOSEN_TEST = OUT / "conflearn_test_probs.parquet"      # gitignored (regenerable)
LOG_PATH = OUT / "conflearn_output.txt"

PROTECTED_MIN_N = 150
PROTECTED_NAMED = ("identity_swap", "rescue_assist")
DELETE_CAP = 0.15
N_BOOT = 1000
CLEAN_P = 0.70          # fixed clean-subset threshold (C3 convention)
WEIGHT_FLOOR = 0.05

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
    h = __import__("hashlib").md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def macro_f1(y, pred, labels) -> float:
    from sklearn.metrics import f1_score
    return float(f1_score(y, pred, labels=labels, average="macro", zero_division=0))


def balanced_weights(y: np.ndarray) -> np.ndarray:
    y = y.astype(int)
    vc = np.bincount(y, minlength=y.max() + 1).astype(float)
    w = np.where(vc > 0, len(y) / (len(vc) * np.maximum(vc, 1.0)), 0.0)
    return w[y]


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------- confident learning
def confident_learning(P: np.ndarray, y: np.ndarray, classes: list[str]):
    """Cleanlab-style confident joint on OOF probabilities. Returns thresholds, joint, flags."""
    n, n_class = P.shape
    q = P[np.arange(n), y]
    thresholds = np.array([q[y == j].mean() if (y == j).any() else 0.0 for j in range(n_class)])
    joint = np.zeros((n_class, n_class), dtype=int)
    conf_cls = np.full(n, -1)
    for i in range(n):
        ok = np.where(P[i] >= thresholds)[0]
        if len(ok):
            j = ok[np.argmax(P[i, ok])]
            joint[y[i], j] += 1          # diagonal counts confident-agreeing rows too
            if j != y[i]:
                conf_cls[i] = j
    flagged = conf_cls >= 0
    margin = np.where(flagged, P[np.arange(n), np.maximum(conf_cls, 0)] - q, -1.0)
    return dict(q=q, thresholds=thresholds, joint=joint, conf_cls=conf_cls, flagged=flagged,
                margin=margin)


def noise_rates(joint: np.ndarray) -> np.ndarray:
    tot = joint.sum(axis=1)
    off = tot - np.diag(joint)
    return np.where(tot > 0, off / np.maximum(tot, 1), 0.0)


def cleaning_plan(cl: dict, y: np.ndarray, classes: list[str], cls_idx: dict[str, int]):
    """Rare-class-safe deletion set + soft weights from one CL estimate.

    Protected classes (named or < PROTECTED_MIN_N) are flagged for diagnostics only. Non-
    protected flagged rows are capped at DELETE_CAP of their given class, most-confident
    conflicts first (largest P[confident] - P[given] margin).
    """
    n = len(y)
    protected = np.zeros(n, dtype=bool)
    for c in classes:
        if c in PROTECTED_NAMED or (y == cls_idx[c]).sum() < PROTECTED_MIN_N:
            protected |= y == cls_idx[c]
    flagged = cl["flagged"] & ~protected
    given = y
    margin = cl["margin"]
    deleted = np.zeros(n, dtype=bool)
    for j in np.unique(given[flagged]):
        idx = np.where((given == j) & flagged)[0]
        cap = int(np.floor(DELETE_CAP * (given == j).sum()))
        if len(idx) > cap:
            order = idx[np.argsort(-margin[idx], kind="mergesort")]
            deleted[order[cap:]] = False
            deleted[order[:cap]] = True
        else:
            deleted[idx] = True
    soft_w = np.ones(n)
    soft_w[flagged] = cl["q"][flagged]
    soft_quality = np.clip(cl["q"], WEIGHT_FLOOR, 1.0)
    soft_quality[protected] = 1.0
    return dict(protected=protected, flagged=flagged, deleted=deleted,
                soft_conflict=soft_w, soft_quality=soft_quality)


# --------------------------------------------------------------------------- nested engine
def assemble_fold(bm, fe1, base, raw, keep_cols, rel_cols, domain, tr_mask, tr_idx, va_idx):
    """One fold's feature assembly (identical to the baseline recipe), shared across variants."""
    as_train = np.zeros(len(base), dtype=bool)
    as_train[np.where(tr_mask)[0][tr_idx]] = True
    Xrel = fe1.fold_relativise(raw, as_train, rel_cols, domain)
    X = pd.concat([base[keep_cols].reset_index(drop=True),
                   Xrel.loc[:, rel_cols].reset_index(drop=True)], axis=1)
    Xtr_full = X.iloc[np.where(tr_mask)[0][tr_idx]]
    Xva_full = X.iloc[np.where(tr_mask)[0][va_idx]]
    return bm.as_categorical(Xtr_full, Xva_full)


def train_members(bm, members, Xtr_c, Xva_c, y_tr, w_tr, keep, n_class):
    """Fit the requested members on the kept/cleaned training rows; return OOF probs.

    `w_tr` must already be aligned to the KEPT rows (variant_weights returns it that way for
    every variant, hard deletion included).
    """
    Xk = Xtr_c.iloc[keep].reset_index(drop=True)
    yk = y_tr[keep]
    wk = w_tr
    if len(wk) != len(yk):
        raise RuntimeError(f"weight vector length {len(wk)} != kept rows {len(yk)}")
    out = {}
    if "lgb_a" in members:
        out["lgb_a"] = bm.fit_lgb(Xk, yk, wk, n_class, leaves=15, lr=0.10, ff=0.8,
                                  subsample=0.9, min_child=20, max_bin=255).predict_proba(Xva_c)
    if "lgb_b" in members:
        out["lgb_b"] = bm.fit_lgb(Xk, yk, wk, n_class, leaves=31, lr=0.07, ff=0.6,
                                  subsample=0.7, min_child=40, max_bin=63).predict_proba(Xva_c)
    if "xgb" in members:
        out["xgb"] = bm.fit_xgb(Xk, yk, wk, n_class).predict_proba(Xva_c)
    return out


def variant_weights(name, y_tr, plan_tr):
    """Sample weights for one cleaning variant over the training rows of a fold.

    `plan_tr` must already be sliced to the training rows (the caller slices the full-length
    plan with tr_idx). baseline ignores the plan.
    """
    if name == "baseline":
        return np.ones(len(y_tr), dtype=bool), balanced_weights(y_tr)
    if name == "hard_delete":
        keep = ~plan_tr["deleted"]
        return keep, balanced_weights(y_tr[keep])
    if name == "soft_conflict":
        return np.ones(len(y_tr), dtype=bool), balanced_weights(y_tr) * plan_tr["soft_conflict"]
    if name == "soft_quality":
        return np.ones(len(y_tr), dtype=bool), balanced_weights(y_tr) * plan_tr["soft_quality"]
    raise ValueError(name)


def nested_pass(bm, fe1, base, raw, keep_cols, rel_cols, domain, tr_mask, y, folds, classes,
                n_class, plans, members, variant_names):
    """One nested pass: per outer fold, CL from other folds -> cleaned training -> predict."""
    n = len(y)
    P_var = {v: np.zeros((n, n_class)) for v in variant_names}
    stats = []
    for k in sorted(np.unique(folds)):
        va_idx = np.where(folds == k)[0]
        tr_idx = np.where(folds != k)[0]
        Xtr_c, Xva_c = assemble_fold(bm, fe1, base, raw, keep_cols, rel_cols, domain,
                                     tr_mask, tr_idx, va_idx)
        for v in variant_names:
            plan_tr = None if v == "baseline" else \
                {kk: plans[k][kk][tr_idx] for kk in plans[k]}
            keep, w_tr = variant_weights(v, y[tr_idx], plan_tr)
            mem = train_members(bm, members, Xtr_c, Xva_c, y[tr_idx], w_tr, keep, n_class)
            P_var[v][va_idx] = np.mean(list(mem.values()), axis=0)
            if v != "baseline":
                stats.append(dict(fold=int(k), variant=v,
                                  n_train=int(len(tr_idx)),
                                  n_deleted=int((~keep).sum()),
                                  n_flagged=int(plan_tr["flagged"].sum()),
                                  n_protected=int(plan_tr["protected"].sum()),
                                  n_downweighted=int((plan_tr["soft_conflict"] < 1).sum()
                                                     if v == "soft_conflict"
                                                     else (plan_tr["soft_quality"] < 1).sum()
                                                     if v == "soft_quality" else 0)))
        p(f"  fold {k}: " + ", ".join(
            f"{v}={macro_f1(y[va_idx], P_var[v][va_idx].argmax(axis=1), list(range(n_class))):.4f}"
            for v in variant_names))
    return P_var, pd.DataFrame(stats)


def bootstrap_paired(y, pred_a, pred_b, labels, n_boot=N_BOOT, seed=SEED):
    rng = np.random.default_rng(seed)
    n = len(y)
    deltas = np.empty(n_boot)
    for i in range(n_boot):
        idx = rng.integers(0, n, n)
        deltas[i] = macro_f1(y[idx], pred_b[idx], labels) - macro_f1(y[idx], pred_a[idx], labels)
    return dict(delta=round(float(deltas.mean()), 5),
                lo=round(float(np.quantile(deltas, 0.025)), 5),
                hi=round(float(np.quantile(deltas, 0.975)), 5),
                p_gt_0=round(float((deltas > 0).mean()), 4), n_boot=n_boot, seed=seed)


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    banner("CONFLEARN - OOF confident learning + nested evaluation (SEED=20261210)")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as TARGET + evaluation reference for TRAIN ships only "
      "(W-CL-1); cleaning touches TRAIN TARGETS ONLY; likely-mislabel table is diagnostic-only")
    p(f"inputs: {ENS_OOF.relative_to(REPO)} md5={md5(ENS_OOF)}")
    p(f"        {ENS_MEMBER_OOF.relative_to(REPO)} md5={md5(ENS_MEMBER_OOF)}")

    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    oof = pd.read_parquet(ENS_OOF)
    mem = pd.read_parquet(ENS_MEMBER_OOF)
    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    cls_idx = {c: i for i, c in enumerate(classes)}
    labels = list(range(len(classes)))
    n_class = len(classes)
    y = oof["y"].to_numpy()
    folds = oof["fold"].to_numpy()
    P_ens = oof[[f"p_{c}" for c in classes]].to_numpy()
    p(f"  ships={len(y)} classes={n_class} folds={sorted(np.unique(folds).tolist())}")

    # ---------------------------------------------------------------- 1. full-train CL diagnostics
    banner("1. confident-learning diagnostics on the FULL frozen ensemble OOF (diagnostic only)")
    cl_full = confident_learning(P_ens, y, classes)
    joint = cl_full["joint"]
    nr = noise_rates(joint)
    off = int(joint.sum() - np.trace(joint))
    p(f"  confident-joint off-diagonal: {off:,} of {len(y):,} ({off / len(y):.1%})")
    p(f"  per-class noise rate (given -> confident elsewhere):")
    diag_rows = []
    for j, c in enumerate(classes):
        n_given = int((y == j).sum())
        diag_rows.append(dict(given=c, n_given=n_given,
                              flagged=int(((y == j) & cl_full["flagged"]).sum()),
                              noise_rate=round(float(nr[j]), 4),
                              protected=bool(c in PROTECTED_NAMED or n_given < PROTECTED_MIN_N)))
    diag = pd.DataFrame(diag_rows)
    p(diag.to_string(index=False))
    pairs = [(classes[a], classes[b], int(joint[a, b])) for a in range(n_class)
             for b in range(n_class) if a != b and joint[a, b] > 0]
    pairs.sort(key=lambda x: -x[2])
    p("  top given->confident conflicts (diagnostic): " +
      ", ".join(f"{a}->{b}={n}" for a, b, n in pairs[:10]))
    long_rows = [dict(given=classes[a], confident=classes[b], count=int(joint[a, b]))
                 for a in range(n_class) for b in range(n_class)]
    pd.DataFrame(long_rows).to_csv(DIAG_CSV, index=False, lineterminator="\n")

    # ---------------------------------------------------------------- 2. mislabel table
    banner("2. likely-mislabel table (train-only, diagnostic; W-CL-1)")
    mis = pd.DataFrame({
        "ship_id": oof["ship_id"].to_numpy(), "fold": folds,
        "given": [classes[v] for v in y],
        "confident": [classes[v] if v >= 0 else "" for v in cl_full["conf_cls"]],
        "p_given": np.round(cl_full["q"], 6),
        "p_confident": np.round(np.where(cl_full["conf_cls"] >= 0,
                                         P_ens[np.arange(len(y)),
                                               np.maximum(cl_full["conf_cls"], 0)], np.nan), 6),
        "quality_q": np.round(cl_full["q"], 6),
        "flagged": cl_full["flagged"],
        "protected": np.zeros(len(y), dtype=bool),
        "deleted_by_plan": np.zeros(len(y), dtype=bool),
        "soft_conflict_weight": np.round(np.ones(len(y)), 6),
    })
    # the SHIPPED cleaning plan uses the FULL-train estimate (this is the artifact Section 5
    # would consume); the nested evaluation below re-estimates per fold (E2)
    plan_full = cleaning_plan(cl_full, y, classes, cls_idx)
    mis["protected"] = plan_full["protected"]
    mis["deleted_by_plan"] = plan_full["deleted"]
    mis["soft_conflict_weight"] = np.round(plan_full["soft_conflict"], 6)
    mis.to_csv(MISLABEL_CSV, index=False, lineterminator="\n")
    p(f"  flagged {int(mis.flagged.sum()):,} · protected {int(mis.protected.sum()):,} "
      f"(flagged but never touched) · deleted_by_plan {int(mis.deleted_by_plan.sum()):,} "
      f"({mis.deleted_by_plan.sum() / len(mis):.1%} of train)")
    per_cls_del = mis[mis.deleted_by_plan].groupby("given").size()
    p("  deletions per given class (cap 15%): "
      + ", ".join(f"{c}={int(n)}" for c, n in per_cls_del.items()))

    # ---------------------------------------------------------------- 3. nested plans
    banner("3. per-fold CL plans (E2: fold k's plan uses folds != k ONLY)")
    n = len(y)
    plans = {}
    for k in sorted(np.unique(folds)):
        pool = np.where(folds != k)[0]
        cl_k = confident_learning(P_ens[pool], y[pool], classes)
        plan_k = cleaning_plan(cl_k, y[pool], classes, cls_idx)
        full = {name: np.zeros(n, dtype=bool) if name in ("protected", "flagged", "deleted")
                else np.ones(n) for name in
                ("protected", "flagged", "deleted", "soft_conflict", "soft_quality")}
        for name in full:
            full[name][pool] = plan_k[name]
        plans[k] = full
        p(f"  fold {k}: pool={len(pool)} flagged={int(plan_k['flagged'].sum())} "
          f"deleted={int(plan_k['deleted'].sum())} protected={int(plan_k['protected'].sum())}")

    # ---------------------------------------------------------------- 4. screen (LGBM-A)
    banner("4. variant screen with the LGBM-A recipe (nested; evaluate on ORIGINAL labels)")
    bm_mod = bm
    man = pd.read_csv(bm_mod.MANIFEST)
    keep_cols = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel_cols = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    base = pd.read_parquet(bm_mod.BASE_PARQUET)
    raw = pd.read_parquet(bm_mod.RAW_PARQUET)
    domain = base["domain"].to_numpy()
    tr_mask = (base["split"] == "train").to_numpy()
    fe1 = bm_mod.load_fe1_module()
    screen_variants = ["baseline", "hard_delete", "soft_conflict", "soft_quality"]
    P_screen, stats_screen = nested_pass(bm_mod, fe1, base, raw, keep_cols, rel_cols, domain,
                                         tr_mask, y, folds, classes, n_class,
                                         plans, ["lgb_a"], screen_variants)
    screen_rows = []
    for v in screen_variants:
        pred = P_screen[v].argmax(axis=1)
        screen_rows.append(dict(stage="screen", model="lgb_a", variant=v,
                                oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                                oof_top1=round(float((pred == y).mean()), 4)))
        p(f"  screen {v:14s} macro-F1={screen_rows[-1]['oof_macro_f1']} "
          f"top-1={screen_rows[-1]['oof_top1']}")
    screen = pd.DataFrame(screen_rows).sort_values("oof_macro_f1", ascending=False)
    best_screen = screen.iloc[0]["variant"]

    # ---------------------------------------------------------------- 5. confirm (ensemble)
    banner("5. confirm stage: full 3-member soft-vote ensemble, baseline vs best screen variant")
    confirm_variants = sorted({best_screen, "baseline"})
    P_conf, stats_conf = nested_pass(bm_mod, fe1, base, raw, keep_cols, rel_cols, domain,
                                     tr_mask, y, folds, classes, n_class,
                                     plans, ["lgb_a", "lgb_b", "xgb"], confirm_variants)
    # baseline must reproduce the frozen ensemble parquet (same recipe, deterministic)
    d_frozen = np.abs(P_conf["baseline"] - P_ens).max()
    p(f"  baseline nested ensemble vs frozen parquet: max |diff| = {d_frozen:.2e}")
    confirm_rows = []
    for v in confirm_variants:
        pred = P_conf[v].argmax(axis=1)
        confirm_rows.append(dict(stage="confirm", model="ensemble_softvote", variant=v,
                                 oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                                 oof_top1=round(float((pred == y).mean()), 4)))
        p(f"  confirm {v:14s} macro-F1={confirm_rows[-1]['oof_macro_f1']} "
          f"top-1={confirm_rows[-1]['oof_top1']}")

    # ---------------------------------------------------------------- 6. metrics + bootstrap
    banner("6. per-class deltas, fixed clean-subset diagnostic, paired bootstrap")
    # fixed clean-subset mask from the FROZEN members (comparable across variants; diagnostic)
    agree = np.zeros(len(y), dtype=int)
    for m in ("lgb_a", "lgb_b", "xgb"):
        pm = mem[[f"p_{m}_{c}" for c in classes]].to_numpy()
        agree += (pm.argmax(axis=1) == y).astype(int)
    given_p = P_ens[np.arange(len(y)), y]
    clean_mask = (agree >= 2) & (given_p >= CLEAN_P)
    p(f"  fixed clean-subset mask: {int(clean_mask.sum()):,} ships "
      f"({clean_mask.mean():.1%}) - DIAGNOSTIC ONLY, never used for selection")
    pc_frames, variant_rows = [], []
    from sklearn.metrics import precision_recall_fscore_support
    for stage, P_var, rows in (("screen", P_screen, screen_variants),
                               ("confirm", P_conf, confirm_variants)):
        for v in rows:
            pred = P_var[v].argmax(axis=1)
            prec, rec, f1s, sup = precision_recall_fscore_support(y, pred, labels=labels,
                                                                  zero_division=0)
            pc = pd.DataFrame({"class": classes, "n": sup, "precision": np.round(prec, 4),
                               "recall": np.round(rec, 4), "f1": np.round(f1s, 4)})
            pc.insert(0, "stage", stage)
            pc.insert(0, "variant", v)
            pc_frames.append(pc)
            variant_rows.extend([r for r in
                                 [dict(stage=stage, variant=v,
                                       oof_macro_f1=round(macro_f1(y, pred, labels), 4),
                                       oof_top1=round(float((pred == y).mean()), 4),
                                       clean_subset_f1=round(macro_f1(y[clean_mask],
                                                                      pred[clean_mask], labels), 4),
                                       clean_n=int(clean_mask.sum()))]])
    fold_rows = []
    for stage, P_var, rows in (("screen", P_screen, screen_variants),
                               ("confirm", P_conf, confirm_variants)):
        for v in rows:
            pred = P_var[v].argmax(axis=1)
            for k in sorted(np.unique(folds)):
                m = folds == k
                fold_rows.append(dict(stage=stage, variant=v, fold=int(k), n=int(m.sum()),
                                      macro_f1=round(macro_f1(y[m], pred[m], labels), 4),
                                      top1=round(float((pred[m] == y[m]).mean()), 4)))
    boot_rows = []
    base_pred = P_conf["baseline"].argmax(axis=1)
    for v in confirm_variants:
        if v == "baseline":
            continue
        b = bootstrap_paired(y, base_pred, P_conf[v].argmax(axis=1), labels)
        boot_rows.append(dict(stage="confirm", variant=v, vs="baseline", **b))
        p(f"  confirm {v:14s} delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] "
          f"p>0={b['p_gt_0']}")
    screen_base_pred = P_screen["baseline"].argmax(axis=1)
    for v in screen_variants:
        if v == "baseline":
            continue
        b = bootstrap_paired(y, screen_base_pred, P_screen[v].argmax(axis=1), labels)
        boot_rows.append(dict(stage="screen", variant=v, vs="baseline", **b))
        p(f"  screen  {v:14s} delta={b['delta']:+.5f} CI=[{b['lo']:+.5f},{b['hi']:+.5f}] "
          f"p>0={b['p_gt_0']}")

    # ---------------------------------------------------------------- 7. choose + artifacts
    banner("7. chosen variant + cleaned-labels artifact + cleaned ensemble retrain")
    conf_tbl = pd.DataFrame([r for r in variant_rows if r["stage"] == "confirm"])
    conf_tbl = conf_tbl.sort_values("oof_macro_f1", ascending=False)
    chosen = conf_tbl.iloc[0]["variant"]
    chosen_f1 = float(conf_tbl.iloc[0]["oof_macro_f1"])
    base_f1 = float(conf_tbl[conf_tbl.variant == "baseline"]["oof_macro_f1"].iloc[0])
    if chosen != "baseline" and chosen_f1 - base_f1 < 1e-4:
        p(f"  {chosen} gains only {chosen_f1 - base_f1:+.5f} - below the 1e-4 materiality bar; "
          "choosing the baseline (simpler, no cleaning)")
        chosen, chosen_f1 = "baseline", base_f1
    p(f"  CHOSEN (nested OOF macro-F1): {chosen} ({chosen_f1:.4f} vs baseline {base_f1:.4f})")
    oof_df = pd.DataFrame({"ship_id": oof["ship_id"].to_numpy(), "fold": folds, "y": y,
                           "pred": P_conf[chosen].argmax(axis=1)})
    for j, c in enumerate(classes):
        oof_df[f"p_{c}"] = np.round(P_conf[chosen][:, j], 8)
    oof_df.to_parquet(CHOSEN_OOF, index=False, compression="zstd")
    p(f"  wrote {CHOSEN_OOF.relative_to(REPO)}: {oof_df.shape} (gitignored, regenerable)")
    # cleaned labels/weights artifact (train-only, diagnostic; the FULL-train plan Section 5
    # would consume). soft_weight is the per-row training weight under the CHOSEN variant
    # (1.0 for rows the plan leaves untouched, incl. all protected rows).
    if chosen == "hard_delete":
        soft_col = np.where(plan_full["deleted"], 0.0, 1.0)
    elif chosen == "soft_conflict":
        soft_col = plan_full["soft_conflict"]
    elif chosen == "soft_quality":
        soft_col = plan_full["soft_quality"]
    else:
        soft_col = np.ones(len(y))
    clean = pd.DataFrame({
        "ship_id": oof["ship_id"].to_numpy(), "fold": folds,
        "label_original": [classes[v] for v in y],
        "cl_flag": cl_full["flagged"],
        "cl_confident": [classes[v] if v >= 0 else "" for v in cl_full["conf_cls"]],
        "quality_q": np.round(cl_full["q"], 6),
        "protected_rare": plan_full["protected"],
        "deleted_by_plan": plan_full["deleted"],
        "soft_weight": np.round(soft_col, 6),
        "chosen_variant": chosen,
    })
    clean.to_csv(CLEAN_CSV, index=False, lineterminator="\n")
    p(f"  wrote {CLEAN_CSV.relative_to(REPO)}: {clean.shape} (train-only, W-CL-1 waiver)")
    # cleaned ensemble retrain on ALL train with the full-train plan -> test probabilities
    # (Section 5 A/B input only; NOT a submission change). Skipped when the baseline wins.
    if chosen == "baseline":
        p("  chosen variant is the baseline -> NO cleaned retrain (recommendation: keep the "
          "original labels); the cleaned-labels artifact above remains diagnostic-only")
    else:
        pass
    if chosen != "baseline":
        if chosen == "hard_delete":
            keep_all = ~plan_full["deleted"]
            w_all = balanced_weights(y[keep_all])
        elif chosen == "soft_conflict":
            keep_all = np.ones(len(y), dtype=bool)
            w_all = balanced_weights(y) * plan_full["soft_conflict"]
        else:
            keep_all = np.ones(len(y), dtype=bool)
            w_all = balanced_weights(y) * plan_full["soft_quality"]
        w_all = w_all[keep_all] if chosen == "hard_delete" else w_all[keep_all]
        as_all = tr_mask.copy()
        Xrel_all = fe1.fold_relativise(raw, as_all, rel_cols, domain)
        X_all = pd.concat([base[keep_cols].reset_index(drop=True),
                           Xrel_all.loc[:, rel_cols].reset_index(drop=True)], axis=1)
        Xtr_all = X_all.loc[tr_mask].reset_index(drop=True)
        Xte_all = X_all.loc[base["split"] == "test"].reset_index(drop=True)
        Xtr_c2, Xte_c2 = bm_mod.as_categorical(Xtr_all, Xte_all)
        te_ships = base.loc[base["split"] == "test", "ship_id"].reset_index(drop=True)
        Xtr_final = Xtr_c2.iloc[keep_all].reset_index(drop=True)
        ytr_all = y[keep_all]
        wtr_all = w_all
        mem_test = {}
    mem_test["lgb_a"] = bm_mod.fit_lgb(Xtr_final, ytr_all, wtr_all, n_class, leaves=15, lr=0.10,
                                       ff=0.8, subsample=0.9, min_child=20, max_bin=255)        .predict_proba(Xte_c2)
    mem_test["lgb_b"] = bm_mod.fit_lgb(Xtr_final, ytr_all, wtr_all, n_class, leaves=31, lr=0.07,
                                       ff=0.6, subsample=0.7, min_child=40, max_bin=63)        .predict_proba(Xte_c2)
    mem_test["xgb"] = bm_mod.fit_xgb(Xtr_final, ytr_all, wtr_all, n_class).predict_proba(Xte_c2)
    P_test = np.mean(list(mem_test.values()), axis=0)
    test_df = pd.DataFrame({"ship_id": te_ships.to_numpy(),
                            "pred": P_test.argmax(axis=1)})
    for j, c in enumerate(classes):
        test_df[f"p_{c}"] = np.round(P_test[:, j], 8)
    test_df.to_parquet(CHOSEN_TEST, index=False, compression="zstd")
    p(f"  wrote {CHOSEN_TEST.relative_to(REPO)}: {test_df.shape} (gitignored, regenerable; "
      f"cleaned retrain on the {chosen} plan - Section 5 A/B only, NOT a submission change)")

    # ---------------------------------------------------------------- 8. validation + saves
    banner("8. validation + artifact saves")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(d_frozen <= 1e-6, f"baseline nested ensemble reproduces the frozen parquet ({d_frozen:.2e})")
    chk(int(mis.protected.sum()) == int((mis.given.isin(["identity_swap", "rescue_assist"])).sum()),
        "protected classes = identity_swap + rescue_assist exactly (flagged, never touched)")
    chk(not (mis.protected & mis.deleted_by_plan).any(), "no protected row is deleted")
    chk(float((mis.deleted_by_plan.sum()) / len(mis)) <= 0.15,
        f"total deletion rate {mis.deleted_by_plan.sum() / len(mis):.3%} <= 15% of train")
    cap_ok = True
    for c, n_del in per_cls_del.items():
        n_given = int((mis.given == c).sum())
        if n_del > np.floor(DELETE_CAP * n_given) + 1:
            cap_ok = False
    chk(cap_ok, "per-class deletion cap (<= 15% of the given class) respected")
    chk(len(oof_df) == 25000 and len(test_df) == 15000, "artifact row counts 25,000 / 15,000")
    chk(abs(P_conf[chosen].sum(axis=1) - 1.0).max() < 1e-5
        and abs(P_test.sum(axis=1) - 1.0).max() < 1e-5, "probabilities sum to 1")
    chk("label" not in " ".join(test_df.columns).lower(), "test artifact carries no label column")

    pd.DataFrame(variant_rows).to_csv(VARIANTS_CSV, index=False, lineterminator="\n")
    pd.concat(pc_frames, ignore_index=True).to_csv(PER_CLASS_CSV, index=False,
                                                   lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    pd.DataFrame(boot_rows).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    stats_all = pd.concat([stats_screen, stats_conf], ignore_index=True)
    stats_all.to_csv(OUT / "conflearn_cleaning_stats.csv", index=False, lineterminator="\n")
    p(stats_all.to_string(index=False))

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())


