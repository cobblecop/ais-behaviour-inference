#!/usr/bin/env python
"""IDSWAP — identity_swap track-discontinuity detector with GLOBAL stitch matching.

LABEL DISCIPLINE (W-IDSWAP-1): train_labels.csv is read ONLY as the supervised target and the
evaluation reference for TRAIN ships. Every feature is label-free (own-ship trajectory,
registry/dimension/firmware fields, and OTHER ships' positions — never their labels). Partner
labels are never used; reciprocity comes from trajectories only. No test/unlabelled labels, no
sample_submission labels, no leaderboard, no external data, no token. No data file is modified;
outputs/submission.csv is never overwritten.

Method:
  1. Per-ship discontinuity scan on consecutive pings (sentinel-cleaned): implied speed, jump
     distance, COG/heading breaks, draught/dimension/ais_class/firmware changes, gaps.
  2. GLOBAL stitch matching (no proximity requirement): discontinuity EVENTS (jumps) are matched
     across ALL ships via a 3-D (x, y, time) KDTree on event endpoints; a partner B is scored by
     the reciprocal continuation error dist(A_before,B_after)+dist(B_before,A_after), and
     stitch_gain = A_self_jump - reciprocal/2.
  3. Per-ship aggregates + a few FE1 context columns; binary LightGBM detector, class-balanced,
     fixed iterations, C1 folds (no outer early stopping), 78 positives protected.
  4. Honest evaluation: OOF AP vs the ensemble identity_swap probability baseline, top-k,
     per-fold, paired bootstrap on AP (1,000, seed 20261210). Candidate submission only if the
     AP delta CI excludes 0.

Run (repo root, pinned env): uv run work/scripts/identity_swap_detector.py
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import average_precision_score, f1_score

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_BOOT = 1000

PINGS = {
    "train": REPO / "train_pings.parquet",
    "test": REPO / "test_pings.parquet",
    "unlabelled": REPO / "unlabelled_pings.parquet",
}
FE1_BASE = FEAT / "fe1_base.parquet"
FOLDS_CSV = OUT / "c1_folds_primary.csv"
CLEAN = OUT / "conflearn_cleaned_labels.csv"
OOF = OUT / "ensemble_add_weighted_oof_probs.parquet"
TEST = OUT / "ensemble_add_weighted_test_probs.parquet"
OVR = OUT / "ovr_ship_scores.parquet"
MULT = OUT / "section5_multipliers.csv"

FEATURES_CSV = OUT / "idswap_ship_features.parquet"     # gitignored (large-ish)
SCORES = OUT / "idswap_ship_scores.parquet"             # gitignored (label-free)
METRICS_CSV = OUT / "idswap_metrics.csv"
PERCLASS_CSV = OUT / "idswap_per_fold.csv"
TOPK_CSV = OUT / "idswap_topk.csv"
BOOT_CSV = OUT / "idswap_bootstrap.csv"
LOG_PATH = OUT / "idswap_output.txt"
SUB = REPO / "outputs" / "submission_idswap.csv"

CTX = ["track_hours", "n_draught", "n_dim_bow", "n_dim_stern", "draught_midtrack_change",
       "n_ais_class", "n_firmware", "n_flag_changes", "n_name_changes",
       "heading_cog_slip_abs", "gap_gt6h", "gap_gt24h", "loiter_far_share", "straightness",
       "vessel_type_code", "flag_code"]
SENT_HEADING = 511.0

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


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * r * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def circular_diff(a, b):
    return np.abs(((b - a + 180.0) % 360.0) - 180.0)


def process_split(name: str):
    """Per-ship discontinuity aggregates + jump events for one pings file (label-free)."""
    t0 = time.time()
    cols = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "draught",
            "dim_bow", "dim_stern", "ais_class", "firmware"]
    d = pd.read_parquet(PINGS[name], columns=cols)
    d = d.sort_values(["ship_id", "ts"], kind="mergesort").reset_index(drop=True)
    ship = d["ship_id"].to_numpy()
    ts = d["ts"].to_numpy(np.int64)
    lat = d["lat"].to_numpy(float)
    lon = d["lon"].to_numpy(float)
    sog = d["sog"].to_numpy(float)
    cog = d["cog"].to_numpy(float)
    heading = d["heading"].to_numpy(float).copy()
    heading[heading == SENT_HEADING] = np.nan
    draught = d["draught"].to_numpy(float)
    dim = d["dim_bow"].to_numpy(float) + d["dim_stern"].to_numpy(float)
    ais = pd.factorize(d["ais_class"].astype("string"))[0]
    fw = pd.factorize(d["firmware"].astype("string"))[0]

    same = ship[1:] == ship[:-1]
    dt = np.diff(ts).astype(float)
    dist = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
    valid_dt = same & (dt > 0)
    impl = np.where(valid_dt & (dt >= 60), dist / (dt / 3600.0), np.nan)
    impl = np.where(np.isfinite(impl), np.clip(impl, 0, 1000), np.nan)
    cogd = circular_diff(cog[:-1], cog[1:])
    had = circular_diff(heading[:-1], heading[1:])
    drd = np.abs(np.diff(draught))
    dimd = np.abs(np.diff(dim))
    aisd = (ais[1:] != ais[:-1]) & same
    fwd = (fw[1:] != fw[:-1]) & same

    edge_ship = ship[:-1][valid_dt]
    e = pd.DataFrame({
        "ship_id": edge_ship,
        "impl": impl[valid_dt], "dist": dist[valid_dt], "dt": dt[valid_dt],
        "cogd": np.where(same, cogd, np.nan)[valid_dt],
        "had": np.where(same, had, np.nan)[valid_dt],
        "sog1": sog[:-1][valid_dt],
        "drd": drd[valid_dt], "dimd": dimd[valid_dt],
        "aisd": aisd[valid_dt].astype(float), "fwd": fwd[valid_dt].astype(float),
    })
    e["imp_gt50"] = (e["impl"] > 50).astype(float)
    e["imp_gt100"] = (e["impl"] > 100).astype(float)
    e["jump_gt50"] = (e["dist"] > 50).astype(float)
    e["jump_gt200"] = (e["dist"] > 200).astype(float)
    e["gap_gt12h"] = (e["dt"] > 43200).astype(float)
    e["cog_break"] = ((e["cogd"] > 90) & (e["sog1"] > 2)).astype(float)
    e["drd_chg"] = (e["drd"] > 0.5).astype(float)
    e["dim_chg"] = (e["dimd"] > 2).astype(float)
    g = e.groupby("ship_id", sort=False)
    agg = pd.DataFrame({
        "n_edges": g.size(),
        "imp_max": g["impl"].max(),
        "imp_mean": g["impl"].mean(),
        "n_imp_gt50": g["imp_gt50"].sum(),
        "n_imp_gt100": g["imp_gt100"].sum(),
        "jump_max": g["dist"].max(),
        "jump_sum": g["dist"].sum(),
        "n_jump_gt50": g["jump_gt50"].sum(),
        "n_jump_gt200": g["jump_gt200"].sum(),
        "dt_max_h": g["dt"].max() / 3600.0,
        "n_gap_gt12h": g["gap_gt12h"].sum(),
        "cog_break_max": g["cogd"].max(),
        "n_cog_gt90": g["cog_break"].sum(),
        "hdg_break_max": g["had"].max(),
        "n_draught_chg": g["drd_chg"].sum(),
        "draught_chg_max": g["drd"].max(),
        "n_dim_chg": g["dim_chg"].sum(),
        "dim_chg_max": g["dimd"].max(),
        "n_aisclass_chg": g["aisd"].sum(),
        "n_fw_chg": g["fwd"].sum(),
    })

    # events: strong discontinuities, top 5 per ship by implied speed
    ev_mask = valid_dt & ((impl > 40) | (dist > 50)) & (dt < 86400)
    ev = pd.DataFrame({
        "ship_id": ship[:-1][ev_mask],
        "t_b": ts[:-1][ev_mask].astype(float), "t_a": ts[1:][ev_mask].astype(float),
        "lat_b": lat[:-1][ev_mask], "lon_b": lon[:-1][ev_mask],
        "lat_a": lat[1:][ev_mask], "lon_a": lon[1:][ev_mask],
        "self_err": dist[ev_mask], "impl": impl[ev_mask],
    })
    ev["ship_id"] = ev["ship_id"].astype(str)
    ev = ev.sort_values(["ship_id", "self_err"], ascending=[True, False])
    ev = ev.groupby("ship_id", sort=False).head(5).reset_index(drop=True)
    p(f"  [{name}] pings={len(d):,} ships={d['ship_id'].nunique():,} "
      f"edges={len(e):,} events={len(ev):,} ({time.time()-t0:.0f}s)")
    return agg, ev


def main() -> int:
    t_start = time.time()
    banner("IDSWAP — identity_swap track-discontinuity + global stitch detector (SEED=20261210)")
    for f in (FE1_BASE, FOLDS_CSV, OOF, TEST, OVR, MULT, CLEAN):
        p(f"input : {f.relative_to(REPO)} md5={md5(f)}")

    banner("1. per-ship discontinuity scan (all 65k ships, label-free)")
    aggs, evs = [], []
    for name in PINGS:
        agg, ev = process_split(name)
        aggs.append(agg)
        evs.append(ev)
    agg = pd.concat(aggs)
    agg.index = agg.index.astype(str)
    events = pd.concat(evs, ignore_index=True)
    p(f"total events for global matching: {len(events):,}")

    # ---------------------------------------------------------------- 2. global stitch
    banner("2. GLOBAL stitch matching (event KDTree over x, y, time — no proximity cap)")
    lat0 = float(np.degrees(np.mean(np.radians(events["lat_b"].to_numpy()))))
    coslat = np.cos(np.radians(lat0))
    KM_PER_DEG = 111.195

    def xyz(lat, lon, t):
        return np.column_stack([(lon * coslat) * KM_PER_DEG, lat * KM_PER_DEG,
                               (t / 3600.0) * 10.0])  # 10 km per hour of time

    A = xyz(events["lat_a"].to_numpy(), events["lon_a"].to_numpy(), events["t_a"].to_numpy())
    tree = cKDTree(A)
    Bq = xyz(events["lat_b"].to_numpy(), events["lon_b"].to_numpy(), events["t_a"].to_numpy())
    dists, idxs = tree.query(Bq, k=12, distance_upper_bound=200.0)

    ev_ship = events["ship_id"].to_numpy()
    ev_tb = events["t_b"].to_numpy()
    ev_ta = events["t_a"].to_numpy()
    ev_pb = np.column_stack([events["lon_b"], events["lat_b"]])
    ev_pa = np.column_stack([events["lon_a"], events["lat_a"]])
    ev_self = events["self_err"].to_numpy()

    best_gain = np.full(len(events), np.nan)
    best_recip = np.full(len(events), np.nan)
    best_partner = np.full(len(events), -1)
    recip_ok = np.zeros(len(events), dtype=bool)
    for i in range(len(events)):
        cand = idxs[i]
        dd = dists[i]
        for j, d3 in zip(cand, dd):
            if not np.isfinite(d3) or j >= len(events) or j == i:
                continue
            if ev_ship[j] == ev_ship[i]:
                continue
            if abs(ev_ta[j] - ev_ta[i]) > 2 * 3600 or abs(ev_tb[j] - ev_tb[i]) > 3 * 3600:
                continue
            pa_b = haversine(ev_pb[i, 1], ev_pb[i, 0], ev_pa[j, 1], ev_pa[j, 0])
            pb_a = haversine(ev_pb[j, 1], ev_pb[j, 0], ev_pa[i, 1], ev_pa[i, 0])
            recip = 0.5 * (pa_b + pb_a)
            if not np.isfinite(best_recip[i]) or recip < best_recip[i]:
                best_recip[i] = recip
                best_gain[i] = ev_self[i] - recip
                best_partner[i] = j
                recip_ok[i] = (pa_b < 100.0) and (pb_a < 100.0)
    events = events.copy()
    events["stitch_gain"] = best_gain
    events["recip_err"] = best_recip
    events["recip_ok"] = recip_ok
    p(f"  matched {int(np.isfinite(best_gain).sum()):,} events; "
      f"recip-consistent (<100 km both ways) {int(recip_ok.sum()):,}")

    g = events.groupby("ship_id")
    stitch = pd.DataFrame({
        "n_ev": g.size(),
        "stitch_gain_max": g["stitch_gain"].max(),
        "stitch_gain_mean": g["stitch_gain"].mean(),
        "n_stitch_pos": g["stitch_gain"].apply(lambda s: int((s > 0).sum())),
        "recip_err_min": g["recip_err"].min(),
        "n_recip_ok": g["recip_ok"].sum(),
        "self_err_max": g["self_err"].max(),
        "impl_ev_max": g["impl"].max(),
    })
    stitch.index = stitch.index.astype(str)

    feats = agg.join(stitch, how="outer")
    p(f"  per-ship feature rows: {len(feats):,}")

    # ---------------------------------------------------------------- 3. context + labels
    banner("3. FE1 context + TRAIN labels + C1 folds")
    base = pd.read_parquet(FE1_BASE)
    ctx = base[["ship_id", "split", "domain"] + CTX].copy()
    ctx = ctx.set_index("ship_id")
    F = ctx.join(feats, how="left")
    F = F.reset_index()
    feats_all = [c for c in F.columns if c not in ("ship_id", "split", "domain")]
    F[feats_all] = F[feats_all].astype(float)
    F[feats_all] = F[feats_all].fillna(0.0)
    F.to_parquet(FEATURES_CSV, index=False, compression="zstd")
    p(f"  wrote {FEATURES_CSV.relative_to(REPO)}: {F.shape} (label-free features)")

    lab = pd.read_csv(REPO / "train_labels.csv")
    classes = sorted(lab["label"].unique().tolist())
    y_all = lab.set_index("ship_id")["label"]
    tr = F["split"].to_numpy() == "train"
    Ftr = F.loc[tr].reset_index(drop=True)
    ships_tr = Ftr["ship_id"].to_numpy()
    y = (y_all.reindex(ships_tr).to_numpy() == "identity_swap").astype(int)
    folds = (pd.read_csv(FOLDS_CSV).set_index("ship_id").loc[ships_tr, "fold"]
             .to_numpy().astype(int))
    fold_ids = sorted(np.unique(folds).tolist())
    p(f"  train ships={len(y):,} positives={int(y.sum())} folds={fold_ids}")

    # ---------------------------------------------------------------- 4. detector OOF
    banner("4. binary detector OOF (LightGBM, class-balanced, fixed iterations, C1 folds)")
    import lightgbm as lgb
    X = Ftr[feats_all].to_numpy(np.float32)
    oof_score = np.zeros(len(y))
    for k in fold_ids:
        tr_i = folds != k
        va_i = folds == k
        n_pos = max(int(y[tr_i].sum()), 1)
        w = np.where(y[tr_i] == 1, len(y[tr_i]) / (2.0 * n_pos),
                     len(y[tr_i]) / (2.0 * max((y[tr_i] == 0).sum(), 1)))
        clf = lgb.LGBMClassifier(objective="binary", n_estimators=300, learning_rate=0.03,
                                 num_leaves=7, min_child_samples=10, colsample_bytree=0.8,
                                 subsample=0.9, subsample_freq=1, deterministic=True,
                                 force_row_wise=True, num_threads=4, random_state=SEED,
                                 verbose=-1, reg_lambda=1.0)
        clf.fit(X[tr_i], y[tr_i], sample_weight=w)
        oof_score[va_i] = clf.predict_proba(X[va_i])[:, 1]
        p(f"  fold {k}: n_pos={int(y[va_i].sum())} "
          f"AP={average_precision_score(y[va_i], oof_score[va_i]):.4f}")

    oofdf = pd.read_parquet(OOF).set_index("ship_id").loc[ships_tr]
    P_cl = oofdf[[f"p_{c}" for c in classes]].to_numpy()
    j_is = classes.index("identity_swap")
    base_score = P_cl[:, j_is]
    ap_det = float(average_precision_score(y, oof_score))
    ap_base = float(average_precision_score(y, base_score))
    p(f"OOF AP detector={ap_det:.4f}  ensemble baseline={ap_base:.4f}")

    # top-k and threshold metrics
    order = np.argsort(-oof_score, kind="mergesort")
    topk_rows = []
    for kk in (25, 50, 100, 250, 500):
        hits = int(y[order[:kk]].sum())
        topk_rows.append(dict(kind="topk", value=kk, hits=hits,
                              precision=round(hits / kk, 4),
                              recall=round(hits / max(int(y.sum()), 1), 4),
                              n_flagged=kk, f1=np.nan))
    thr_rows = []
    for t in (0.1, 0.2, 0.3, 0.5, 0.7):
        flag = oof_score >= t
        tp = int((flag & (y == 1)).sum())
        thr_rows.append(dict(kind="threshold", value=t, hits=tp,
                             precision=round(tp / max(int(flag.sum()), 1), 4),
                             recall=round(tp / max(int(y.sum()), 1), 4),
                             n_flagged=int(flag.sum()),
                             f1=round(2 * tp / max(int(flag.sum()) + int(y.sum()), 1), 4)))
    fold_rows = []
    for k in fold_ids:
        m = folds == k
        fold_rows.append(dict(fold=int(k), n_pos=int(y[m].sum()),
                              ap_detector=round(float(average_precision_score(y[m],
                                                                             oof_score[m])), 4),
                              ap_baseline=round(float(average_precision_score(y[m],
                                                                             base_score[m])), 4)))

    # paired bootstrap on AP
    rng = np.random.default_rng(SEED)
    deltas = np.empty(N_BOOT)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].sum() == 0:
            deltas[i] = 0.0
            continue
        deltas[i] = (average_precision_score(y[idx], oof_score[idx])
                     - average_precision_score(y[idx], base_score[idx]))
    boot = dict(ap_detector=round(ap_det, 4), ap_ensemble=round(ap_base, 4),
                delta=round(ap_det - ap_base, 4),
                lo=round(float(np.quantile(deltas, 0.025)), 4),
                hi=round(float(np.quantile(deltas, 0.975)), 4),
                p_gt0=round(float((deltas > 0).mean()), 3), n_boot=N_BOOT, seed=SEED)
    p(f"paired bootstrap AP delta={boot['delta']:+.4f} "
      f"CI=[{boot['lo']:+.4f},{boot['hi']:+.4f}] p>0={boot['p_gt0']}")
    adopted = bool(boot["delta"] > 0 and boot["lo"] > 0)
    p(f"signal CI-supported={adopted}")

    # ---------------------------------------------------------------- 5. all-ship scores
    banner("5. per-ship scores for all 65k (train = OOF, test/unlabelled = full-train fit)")
    n_pos = max(int(y.sum()), 1)
    w_all = np.where(y == 1, len(y) / (2.0 * n_pos), len(y) / (2.0 * max((y == 0).sum(), 1)))
    clf_full = lgb.LGBMClassifier(objective="binary", n_estimators=300, learning_rate=0.03,
                                  num_leaves=7, min_child_samples=10, colsample_bytree=0.8,
                                  subsample=0.9, subsample_freq=1, deterministic=True,
                                  force_row_wise=True, num_threads=4, random_state=SEED,
                                  verbose=-1, reg_lambda=1.0)
    clf_full.fit(X, y, sample_weight=w_all)
    Xall = F[feats_all].to_numpy(np.float32)
    s_all = clf_full.predict_proba(Xall)[:, 1]
    s_all[tr] = oof_score
    score_df = pd.DataFrame({"ship_id": F["ship_id"], "split": F["split"],
                             "score_source": np.where(tr, "oof", "full_fit"),
                             "idswap_score": np.round(s_all, 8)})
    assert not any(c in score_df.columns for c in ("label", "y", "fold", "pred"))
    score_df.to_parquet(SCORES, index=False, compression="zstd")
    p(f"  wrote {SCORES.relative_to(REPO)}: {score_df.shape} (label-free)")

    # ---------------------------------------------------------------- 6. candidate submission
    if adopted:
        banner("6. CI-supported -> candidate outputs/submission_idswap.csv (submission.csv safe)")
        te = pd.read_parquet(TEST).set_index("ship_id")
        Pt = te[[f"p_{c}" for c in classes]].to_numpy()
        mult = pd.read_csv(MULT)
        med = mult.loc[mult["fold"] == "median"].iloc[0]
        wc = np.array([float(med[c]) for c in classes])
        alpha = float(med["rescue_alpha"])
        ovr = pd.read_parquet(OVR).set_index("ship_id")
        s_res = ovr.loc[te.index, "ovr_rescue_assist"].to_numpy(float)
        S = Pt * wc[None, :]
        S[:, classes.index("rescue_assist")] += alpha * s_res
        sc = score_df.set_index("ship_id").loc[te.index, "idswap_score"].to_numpy()
        # boost identity_swap probability by the detector's calibrated rank score
        boost = 1.0 + 2.0 * sc
        S[:, j_is] *= boost
        pred = S.argmax(1)
        sample = pd.read_csv(REPO / "sample_submission.csv")
        sub = pd.DataFrame({"id": sample["id"],
                            "label": pd.Series([classes[i] for i in pred],
                                               index=te.index.to_numpy())
                            .reindex(sample["id"]).to_numpy()})
        assert len(sub) == 15000 and set(sub["id"]) == set(sample["id"])
        assert sub["label"].isin(classes).all() and not sub["label"].isna().any()
        sub.to_csv(SUB, index=False, lineterminator="\n")
        p(f"  wrote {SUB.relative_to(REPO)} (candidate; submission.csv untouched)")
    else:
        p("6. NOT CI-supported -> no candidate submission written (submission.csv untouched)")

    # ---------------------------------------------------------------- 7. artifacts
    pd.DataFrame([dict(model="idswap_detector", oof_ap=round(ap_det, 4)),
                  dict(model="ensemble_identity_swap_baseline", oof_ap=round(ap_base, 4)),
                  dict(model="delta", oof_ap=round(ap_det - ap_base, 4)),
                  dict(model="signal_ci_supported", oof_ap=float(adopted))]).to_csv(
        METRICS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(PERCLASS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(topk_rows + thr_rows).to_csv(TOPK_CSV, index=False, lineterminator="\n")
    pd.DataFrame([boot]).to_csv(BOOT_CSV, index=False, lineterminator="\n")
    p("")
    p("top-k:" + " | ".join(f"k={r['value']} hits={r['hits']} prec={r['precision']}"
                            for r in topk_rows))
    p(f"wall clock: {time.time()-t_start:.0f}s (printed only)")
    LOG_PATH.write_text("\n".join(LOG) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())