#!/usr/bin/env python
"""SAERENS — BB class-prior correction from unlabelled data (Section 5, parallel-safe).

LABEL DISCIPLINE (W-SAER-1): train_labels.csv is read ONLY for the SOURCE prior pi_s (TRAIN
distribution) and as the evaluation reference for TRAIN ships. Unlabelled BB ships and TEST ships
are never labelled. No label-derived feature, no leaderboard, no sample_submission labels, no
external data, no token. This is a PRIOR-SHIFT adjustment, not a supervised gain, and claims no BB
accuracy. No data file is modified. outputs/submission.csv and section5_* are NEVER written.

Pipeline:
  1. Label-free BB (unlabelled, 25k) probabilities from the adopted full-train recipe:
     0.35 * cleaned 3-member soft-vote (lgb_a, lgb_b, xgb; balanced * soft_conflict weights)
     + 0.65 * full-train CatBoost multiclass (the ensemble-add test-weight analogue).
  2. Saerens-Latinne-Decaestecker EM on the BB posteriors against the TRAIN source prior
     (deterministic, fixed 300 iterations / tol 1e-10, no RNG).
  3. Validate with a deterministic simulated prior shift on the AS OOF posteriors (importance
     weights q(y)/pi_s(y) using TRAIN labels) and confirm the EM recovers the simulated prior.
  4. Apply pi_hat / pi_s to the TEST posteriors, then the existing Section 5 rule (median
     multipliers + rescue alpha), and write outputs/submission_saerens.csv ONLY.

Run (repo root, pinned env): uv run work/scripts/saerens_prior.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
EM_ITERS = 300
EM_TOL = 1e-10

FE1_BASE = FEAT / "fe1_base.parquet"
FE1_RAW = FEAT / "fe1_raw_components.parquet"
MANIFEST = FEAT / "fe1_feature_manifest.csv"
CLEAN = OUT / "conflearn_cleaned_labels.csv"
OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
OVR = OUT / "ovr_ship_scores.parquet"
MULT = OUT / "section5_multipliers.csv"
BB_PROBS = OUT / "saerens_unlabelled_probs.parquet"   # gitignored

PRIORS_CSV = OUT / "saerens_priors.csv"
SHIFT_CSV = OUT / "saerens_shift.csv"
RECOVERY_CSV = OUT / "saerens_recovery.csv"
DIST_CSV = OUT / "saerens_candidate_distribution.csv"
METRICS_CSV = OUT / "saerens_metrics.csv"
SUB = REPO / "outputs" / "submission_saerens.csv"
LOG_PATH = OUT / "saerens_output.txt"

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


def load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def saerens_em(P, pi_s, n_iter=EM_ITERS, tol=EM_TOL):
    """Saerens-Latinne-Decaestecker EM. Deterministic; returns (pi_t, n_iter_used)."""
    pi_s = np.asarray(pi_s, dtype=float)
    pi_s = pi_s / pi_s.sum()
    pi_t = pi_s.copy()
    for it in range(1, n_iter + 1):
        w = pi_t / np.maximum(pi_s, 1e-12)
        Q = P * w[None, :]
        Q /= np.maximum(Q.sum(1, keepdims=True), 1e-12)
        new = Q.mean(0)
        new = new / new.sum()
        if np.abs(new - pi_t).sum() < tol:
            return new, it
        pi_t = new
    return pi_t, n_iter


def saerens_em_weighted(P, pi_s, row_w, n_iter=EM_ITERS, tol=EM_TOL):
    """Weighted variant for the simulated prior shift (row_w simulates the target composition)."""
    pi_s = np.asarray(pi_s, dtype=float)
    pi_s = pi_s / pi_s.sum()
    pi_t = pi_s.copy()
    rw = np.asarray(row_w, dtype=float)
    rw = rw / rw.sum()
    for it in range(1, n_iter + 1):
        w = pi_t / np.maximum(pi_s, 1e-12)
        Q = P * w[None, :]
        Q /= np.maximum(Q.sum(1, keepdims=True), 1e-12)
        new = (Q * rw[:, None]).sum(0)
        new = new / new.sum()
        if np.abs(new - pi_t).sum() < tol:
            return new, it
        pi_t = new
    return pi_t, n_iter


def kl(a, b):
    a = np.asarray(a, float) + 1e-12
    b = np.asarray(b, float) + 1e-12
    return float(np.sum(a * np.log(a / b)))


def main() -> int:
    banner("SAERENS — BB class-prior correction (deterministic EM, SEED-free)")
    bm = load_module("baseline_model", REPO / "work" / "scripts" / "baseline_model.py")
    fe1 = bm.load_fe1_module()
    for f in (OOF, TEST, CLEAN, MULT, OVR, FE1_BASE, FE1_RAW):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    man = pd.read_csv(MANIFEST)
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    base = pd.read_parquet(FE1_BASE)
    raw = pd.read_parquet(FE1_RAW)
    domain = base["domain"].to_numpy()
    split = base["split"].to_numpy()
    ships = base["ship_id"].to_numpy()
    tr_mask = split == "train"
    tr_pos = np.where(tr_mask)[0]
    un_pos = np.where(split == "unlabelled")[0]
    te_pos = np.where(split == "test")[0]
    ships_tr = ships[tr_pos]

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    n_class = len(classes)
    cls_idx = {c: i for i, c in enumerate(classes)}
    y = lab.set_index("ship_id")["label"].map(cls_idx).reindex(ships_tr).to_numpy().astype(int)
    pi_s = np.bincount(y, minlength=n_class).astype(float)
    pi_s /= pi_s.sum()
    p("TRAIN source prior pi_s: " + ", ".join(f"{c}={pi_s[i]:.4f}"
                                              for i, c in enumerate(classes)))

    clean = pd.read_csv(CLEAN).set_index("ship_id").loc[ships_tr]
    soft = clean["soft_weight"].to_numpy().astype(float)

    # ---------------------------------------------------------------- 1. BB unlabelled probs
    banner("1. label-free BB probabilities (adopted full-train recipe)")
    xrel = fe1.fold_relativise(raw, tr_mask.copy(), rel, domain)
    X = pd.concat([base[keep].reset_index(drop=True),
                   xrel.loc[:, rel].reset_index(drop=True)], axis=1)
    drop1 = set(man.loc[man.decision == "DROP", "feature"])
    assert not [c for c in X.columns if c in drop1], "DROP feature reached the matrix"
    assert not any(c.startswith("g8") or "group8" in c.lower() for c in X.columns)
    Xtr = X.iloc[tr_pos].reset_index(drop=True)
    Xun = X.iloc[un_pos].reset_index(drop=True)
    Xtr_c, Xun_c = bm.as_categorical(Xtr, Xun)

    w = bm.balanced_weights(y) * soft
    p("  fitting cleaned soft-vote members (lgb_a, lgb_b, xgb) on all TRAIN rows ...")
    members = [
        bm.fit_lgb(Xtr_c, y, w, n_class, leaves=15, lr=0.10, ff=0.8, subsample=0.9,
                   min_child=20, max_bin=255),
        bm.fit_lgb(Xtr_c, y, w, n_class, leaves=31, lr=0.07, ff=0.6, subsample=0.7,
                   min_child=40, max_bin=63),
        bm.fit_xgb(Xtr_c, y, w, n_class),
    ]
    P_sv = np.mean([m.predict_proba(Xun_c) for m in members], axis=0)
    p("  fitting full-train CatBoost multiclass (500 iters) ...")
    from catboost import CatBoostClassifier
    cb = CatBoostClassifier(iterations=500, depth=6, learning_rate=0.08, l2_leaf_reg=3.0,
                            loss_function="MultiClass", random_seed=SEED, thread_count=4,
                            bootstrap_type="Bernoulli", subsample=0.9,
                            allow_writing_files=False, verbose=False)
    # CatBoost takes the native categorical strings
    Xtr_cb = Xtr.copy()
    Xun_cb = Xun.copy()
    cat_cols = [c for c in bm.CATS if c in Xtr_cb.columns]
    for c in cat_cols:
        Xtr_cb[c] = Xtr_cb[c].astype("string").fillna("__NA__").astype(str)
        Xun_cb[c] = Xun_cb[c].astype("string").fillna("__NA__").astype(str)
    cb.fit(Xtr_cb, y, cat_features=cat_cols if cat_cols else None, sample_weight=w)
    P_cb = cb.predict_proba(Xun_cb)
    W_TEST = 0.65  # Section 5 / CATBOOST-OVR fixed test weight on the CatBoost component
    P_bb = (1.0 - W_TEST) * P_sv + W_TEST * P_cb
    P_bb /= P_bb.sum(1, keepdims=True)
    bb = pd.DataFrame({"ship_id": ships[un_pos]})
    for j, c in enumerate(classes):
        bb[f"p_{c}"] = np.round(P_bb[:, j], 8)
    bb.to_parquet(BB_PROBS, index=False, compression="zstd")
    p(f"  wrote {BB_PROBS.relative_to(REPO)}: {bb.shape} (gitignored, label-free)")
    p(f"  BB argmax distribution: {pd.Series([classes[i] for i in P_bb.argmax(1)])
                                   .value_counts().to_dict()}")

    # ---------------------------------------------------------------- 2. EM on BB
    banner("2. Saerens EM on BB posteriors (pi_s = TRAIN prior)")
    pi_bb, it_bb = saerens_em(P_bb, pi_s)
    p(f"  EM converged after {it_bb} iterations")
    for i, c in enumerate(classes):
        p(f"  {c:22s} AS={pi_s[i]:.4f} -> BB={pi_bb[i]:.4f} (x{pi_bb[i]/max(pi_s[i],1e-12):.2f})")
    shift = dict(kl_bb_vs_as=round(kl(pi_bb, pi_s), 6),
                 kl_as_vs_bb=round(kl(pi_s, pi_bb), 6),
                 tv=round(0.5 * float(np.abs(pi_bb - pi_s).sum()), 6),
                 l1=round(float(np.abs(pi_bb - pi_s).sum()), 6),
                 js=round(0.5 * kl(pi_bb, (pi_bb + pi_s) / 2)
                          + 0.5 * kl(pi_s, (pi_bb + pi_s) / 2), 6),
                 em_iters=int(it_bb))
    p(f"  KL(BB||AS)={shift['kl_bb_vs_as']} JS={shift['js']} TV={shift['tv']}")

    # ---------------------------------------------------------------- 3. simulated recovery
    banner("3. simulated prior shift on AS OOF + EM recovery (deterministic)")
    oof = pd.read_parquet(OOF).set_index("ship_id").loc[ships_tr]
    y_oof = oof["y"].to_numpy().astype(int)
    P_as = oof[[f"p_{c}" for c in classes]].to_numpy()
    assert (y_oof == y).all()
    # deterministic importance weights q(y)/pi_s(y) simulate a target with prior q exactly
    sims = [("estimated_bb_prior", pi_bb), ("uniform", np.ones(n_class) / n_class)]
    rec_rows = []
    for name, q in sims:
        rw = np.array([q[yy] / max(pi_s[yy], 1e-12) for yy in y_oof])
        rec, it = saerens_em_weighted(P_as, pi_s, rw)
        l1 = float(np.abs(rec - q).sum())
        rec_rows.append(dict(simulation=name, em_iters=int(it),
                             l1_error=round(l1, 6),
                             max_abs_error=round(float(np.abs(rec - q).max()), 6),
                             recovered=";".join(f"{c}={rec[i]:.4f}"
                                                for i, c in enumerate(classes)),
                             target=";".join(f"{c}={q[i]:.4f}" for i, c in enumerate(classes))))
        p(f"  simulate {name}: L1(EM-recovered, target)={l1:.2e} after {it} iters")

    # ---------------------------------------------------------------- 4. test correction
    banner("4. apply pi_bb/pi_s to TEST posteriors, then the Section 5 rule")
    te = pd.read_parquet(TEST).set_index("ship_id")
    Pt = te[[f"p_{c}" for c in classes]].to_numpy()
    prior_w = pi_bb / np.maximum(pi_s, 1e-12)
    Pt_corr = Pt * prior_w[None, :]
    Pt_corr /= np.maximum(Pt_corr.sum(1, keepdims=True), 1e-12)

    mult = pd.read_csv(MULT)
    med = mult.loc[mult["fold"] == "median"].iloc[0]
    wc = np.array([float(med[c]) for c in classes])
    alpha = float(med["rescue_alpha"])
    ovr = pd.read_parquet(OVR).set_index("ship_id")
    s_rescue = ovr.loc[te.index, "ovr_rescue_assist"].to_numpy().astype(float)
    j_rescue = cls_idx["rescue_assist"]
    S = Pt_corr * wc[None, :]
    S[:, j_rescue] += alpha * s_rescue
    pred = S.argmax(1)

    sample = pd.read_csv(REPO / "sample_submission.csv")
    sub = pd.DataFrame({"id": sample["id"],
                        "label": pd.Series([classes[i] for i in pred],
                                           index=te.index.to_numpy())
                        .reindex(sample["id"]).to_numpy()})
    assert len(sub) == 15000 and sub["id"].is_unique
    assert set(sub["id"]) == set(sample["id"]) and sub["label"].isin(classes).all()
    assert not sub["label"].isna().any()
    sub.to_csv(SUB, index=False, lineterminator="\n")
    p(f"wrote {SUB.relative_to(REPO)} (Section 5 rule: median multipliers + alpha={alpha})")
    p(f"candidate distribution: {sub['label'].value_counts().to_dict()}")

    # ---------------------------------------------------------------- 5. metrics
    priors = pd.DataFrame(dict(cls=classes, as_prior=np.round(pi_s, 6),
                               bb_prior_em=np.round(pi_bb, 6),
                               ratio=np.round(pi_bb / np.maximum(pi_s, 1e-12), 4)))
    priors.to_csv(PRIORS_CSV, index=False, lineterminator="\n")
    pd.DataFrame([shift]).to_csv(SHIFT_CSV, index=False, lineterminator="\n")
    pd.DataFrame(rec_rows).to_csv(RECOVERY_CSV, index=False, lineterminator="\n")
    cur = pd.read_csv(REPO / "outputs" / "submission.csv")
    dist = pd.DataFrame({"cls": classes,
                         "current_submission": [int((cur["label"] == c).sum()) for c in classes],
                         "saerens_candidate": [int((sub["label"] == c).sum()) for c in classes]})
    dist.to_csv(DIST_CSV, index=False, lineterminator="\n")
    rec_ok = all(r["l1_error"] < 1e-4 for r in rec_rows)
    zero_classes = int((pi_bb < 1e-4).sum())
    rare_mask = pi_s < 0.02
    max_rare_bb = float(pi_bb[rare_mask].max()) if rare_mask.any() else 0.0
    # Degeneracy: any class collapses to ~0, or a rare class (pi_s < 2%) is inflated above 10%.
    rare_collapse = bool(zero_classes > 0 or max_rare_bb > 0.10)
    plausible = bool(pi_bb.min() > 0 and not rare_collapse)
    recommend = bool(plausible and rec_ok)
    pd.DataFrame([dict(plausible=plausible, rare_collapse=rare_collapse,
                       zero_classes=zero_classes, max_rare_bb_prior=round(max_rare_bb, 6),
                       recovery_ok=rec_ok, recommend_adopt=recommend,
                       n_boot="n/a", seed="SEED-free EM")]).to_csv(
        METRICS_CSV, index=False, lineterminator="\n")
    p("")
    p(f"plausible={plausible} rare_collapse={rare_collapse} zero_classes={zero_classes} "
      f"max_rare_bb={max_rare_bb:.4f} recovery_ok={rec_ok} recommend_adopt={recommend}")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())