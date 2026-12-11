#!/usr/bin/env python
"""PAIRWISE — identity_swap stitch, rescue_assist tow, and the 4-class edge classifier.

*** LABEL DISCIPLINE (W-PAIR-1): train_labels.csv is read ONLY as the supervised TARGET for
    edge supervision and as the evaluation reference for TRAIN ships. Partner labels are NEVER
    features; no pair label exists anywhere in the feature block; the edge dataset and the
    per-ship score tables contain no label column at all. No sample_submission label, no
    leaderboard, no external data, no token. ***

Inputs (all label-free artefacts):
  work/features/fe2_encounter.parquet      Group 6 per-ship block (alignment/split only here)
  work/reports/fe2_episodes.parquet        102,278 episodes at 5/1/0.5/0.2 km (label-free)
  work/features/fe1_base.parquet           ship_id / split / domain alignment
  work/reports/c1_folds_primary.csv        C1 primary folds (encounter+owner components, cap 100)
  vessels.csv, ports.csv                   static registries (E1-safe: time-invariant)

Edge unit: one row per unordered PAIR with at least one episode at the 1 km primary threshold
(the FE2 PRIMARY), features aggregated over that pair's episodes at every threshold plus
label-free +/-6 h ping windows around each 1 km episode. train<->BB pairs do not exist
(measured: 0), so supervised training uses the train<->train pairs only; BB edges
(test<->test, test<->unlabelled, unlabelled<->unlabelled) are scored by the full fit and can
never leak a label (they have none).

Detectors
  B  identity_swap stitch  -> positives require BOTH endpoints labelled identity_swap.
     Measured: 0 such pairs at every threshold (only 6/78 identity_swap ships have any 1 km
     episode) -> NOT TRAINABLE; the script reports the stitch diagnostics and skips the model.
  C  rescue_assist tow     -> positives require BOTH endpoints labelled rescue_assist (5 pairs).
  D  4-class one-vs-rest   -> fuel_transfer (59), catch_transshipment (50), rescue_assist (5),
     identity_swap (0 -> skipped). Reciprocity is enforced from predicted probabilities only.

Outputs
  work/features/pairwise_edges.parquet         edge dataset (NO label columns)      [tracked]
  work/features/pairwise_edge_manifest.csv     KS/PSI/nan gate for the edge features [tracked]
  work/features/pairwise_ship_scores.parquet   per-ship detector scores (NO labels)  [tracked]
  work/reports/pairwise_oof_edges.parquet      edge-level OOF probs + TRAIN y        [ignored]
  work/reports/pairwise_*.csv                  OOF metrics / folds / coverage / stitch [tracked]
  work/reports/pairwise_output.txt             deterministic log

Run (repo root, pinned env):  uv run work/scripts/pairwise_detectors.py
"""
from __future__ import annotations

import importlib.util
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, precision_recall_fscore_support

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

EPISODES = OUT / "fe2_episodes.parquet"
BASE_PARQUET = FEAT / "fe1_base.parquet"
FOLDS = OUT / "c1_folds_primary.csv"
PINGS = [REPO / "train_pings.parquet", REPO / "unlabelled_pings.parquet",
         REPO / "test_pings.parquet"]

EDGES_PARQUET = FEAT / "pairwise_edges.parquet"
MANIFEST_CSV = FEAT / "pairwise_edge_manifest.csv"
SCORES_PARQUET = FEAT / "pairwise_ship_scores.parquet"
OOF_PARQUET = OUT / "pairwise_oof_edges.parquet"
METRICS_CSV = OUT / "pairwise_metrics.csv"
PER_CLASS_CSV = OUT / "pairwise_per_class.csv"
FOLD_CSV = OUT / "pairwise_fold_metrics.csv"
COVERAGE_CSV = OUT / "pairwise_coverage.csv"
STITCH_CSV = OUT / "pairwise_stitch_diagnostics.csv"
SCORE_SUMMARY_CSV = OUT / "pairwise_score_summary.csv"
LOG_PATH = OUT / "pairwise_output.txt"

PRIMARY = 1.0
WINDOW_S = 21600            # +/- 6 h context window around each 1 km episode
PORT_RADIUS_KM = 400.0      # toward-port bearing is only meaningful this close to a port
CLASSES = ["fuel_transfer", "catch_transshipment", "rescue_assist", "identity_swap"]
VTYPES = ["cargo", "fishing", "tanker", "research", "reefer", "bunker", "tug"]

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


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * 6371.0 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def balanced_weights(y: np.ndarray) -> np.ndarray:
    """E8: class-balanced weights from the training edges only."""
    y = y.astype(int)
    vc = np.bincount(y, minlength=2).astype(float)
    w = np.where(vc > 0, len(y) / (2 * np.maximum(vc, 1.0)), 0.0)
    return w[y]


def fit_lgb(Xtr, ytr, wtr):
    import lightgbm as lgb

    clf = lgb.LGBMClassifier(
        objective="binary", n_estimators=200, learning_rate=0.10, num_leaves=15,
        min_child_samples=20, colsample_bytree=0.8, subsample=0.9, subsample_freq=1,
        max_bin=255, deterministic=True, force_row_wise=True, num_threads=4,
        random_state=SEED, verbose=-1)
    clf.fit(Xtr, ytr, sample_weight=wtr)
    return clf


# --------------------------------------------------------------------------- episodes -> edges
def pair_aggregates(eps: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the 1 km episodes of each pair into symmetric edge features."""
    g = eps.groupby("pair", sort=True)
    out = pd.DataFrame(index=g.size().index)
    out["ep_n"] = g.size()
    out["time_h"] = g["duration_s"].sum() / 3600.0
    out["dur_max_h"] = g["duration_s"].max() / 3600.0
    out["t_span_h"] = (g["t_end"].max() - g["t_start"].min()) / 3600.0
    out["dist_min_km"] = g["min_dist_km"].min()
    out["dist_med_km"] = g["med_dist_km"].mean()
    out["rel_sog_mean"] = g["rel_sog"].mean()
    out["rel_sog_max"] = g["rel_sog"].max()
    out["cog_align_mean"] = g["cog_align"].mean()
    out["cog_align_min"] = g["cog_align"].min()
    out["cog_same_frac"] = g["cog_same_frac"].mean()
    out["cog_opp_frac"] = g["cog_opp_frac"].mean()
    out["shared_slow_mean"] = g["shared_slow_frac"].mean()
    out["shared_slow_max"] = g["shared_slow_frac"].max()
    out["night_frac"] = g["night_frac"].mean()
    out["dist_shore_km"] = g["dist_shore_km"].mean()
    out["depth_m"] = g["depth_m"].mean()
    nav2_hi = eps[["a_nav2_frac", "b_nav2_frac"]].max(axis=1)
    nav2_lo = eps[["a_nav2_frac", "b_nav2_frac"]].min(axis=1)
    dr_max = eps[["draught_a_delta", "draught_b_delta"]].max(axis=1)
    out["nav2_hi_mean"] = nav2_hi.groupby(eps["pair"]).mean()
    out["nav2_lo_mean"] = nav2_lo.groupby(eps["pair"]).mean()
    out["draught_diff_min_m"] = g["draught_diff_m"].min()
    out["draught_delta_max_m"] = dr_max.groupby(eps["pair"]).max()
    out["loa_close_any"] = g["loa_close"].max()
    meta = g.agg(a_ship=("a_ship", "first"), b_ship=("b_ship", "first"))
    return out.join(meta).reset_index()


def threshold_context(eps_all: pd.DataFrame, pairs: pd.Index) -> pd.DataFrame:
    """Per-pair context from the other distance thresholds (label-free geometry)."""
    rows = {}
    for thr, tag in ((5.0, "5km"), (0.5, "0p5km"), (0.2, "0p2km")):
        e = eps_all[eps_all.thr == thr]
        g = e.groupby("pair", sort=True)
        rows[f"ep_n_{tag}"] = g.size()
        rows[f"time_h_{tag}"] = g["duration_s"].sum() / 3600.0
        rows[f"dist_min_{tag}"] = g["min_dist_km"].min()
    ctx = pd.DataFrame(rows).reindex(pairs)
    # pairs absent at a threshold genuinely had no episode there -> 0 episodes / 0 time,
    # but their tighter minimum distance is undefined (NaN, never imputed)
    for tag in ("5km", "0p5km", "0p2km"):
        ctx[f"ep_n_{tag}"] = ctx[f"ep_n_{tag}"].fillna(0)
        ctx[f"time_h_{tag}"] = ctx[f"time_h_{tag}"].fillna(0.0)
    return ctx.reset_index(names="pair")


def gap_features(eps: pd.DataFrame) -> pd.DataFrame:
    """Per-pair gap features from each endpoint's neighbouring 1 km episodes (any partner).

    For every episode, each ship contributes its gap to its own previous/next episode; the
    pair feature is the symmetric envelope over both roles and all of the pair's episodes.
    """
    fwd = eps[["eid", "a_ship", "t_start", "t_end"]].rename(columns={"a_ship": "ship"})
    fwd["role"] = "a"
    rev = eps[["eid", "b_ship", "t_start", "t_end"]].rename(columns={"b_ship": "ship"})
    rev["role"] = "b"
    sides = pd.concat([fwd, rev], ignore_index=True)
    sides = sides.sort_values(["ship", "t_start"], kind="mergesort").reset_index(drop=True)
    prev_end = sides.groupby("ship")["t_end"].shift(1)
    next_start = sides.groupby("ship")["t_start"].shift(-1)
    sides["gap_pre_h"] = (sides["t_start"] - prev_end) / 3600.0
    sides["gap_post_h"] = (next_start - sides["t_end"]) / 3600.0
    sides["first_enc"] = prev_end.isna().astype(float)
    piv = sides.pivot_table(index="eid", columns="role",
                            values=["gap_pre_h", "gap_post_h", "first_enc"], aggfunc="first")
    piv.columns = [f"{m}_{r}" for m, r in piv.columns]
    ep = eps[["eid", "pair"]].merge(piv.reset_index(), on="eid", how="left")
    ep["gap_pre_min_row"] = ep[["gap_pre_h_a", "gap_pre_h_b"]].min(axis=1)
    ep["gap_pre_mean_row"] = ep[["gap_pre_h_a", "gap_pre_h_b"]].mean(axis=1)
    ep["gap_post_min_row"] = ep[["gap_post_h_a", "gap_post_h_b"]].min(axis=1)
    ep["gap_post_mean_row"] = ep[["gap_post_h_a", "gap_post_h_b"]].mean(axis=1)
    ep["first_enc_row"] = ep[["first_enc_a", "first_enc_b"]].max(axis=1)
    g = ep.groupby("pair", sort=True)
    out = pd.DataFrame(index=g.size().index)
    out["gap_pre_h_min"] = g["gap_pre_min_row"].min()
    out["gap_pre_h_mean"] = g["gap_pre_mean_row"].mean()
    out["gap_post_h_min"] = g["gap_post_min_row"].min()
    out["gap_post_h_mean"] = g["gap_post_mean_row"].mean()
    out["first_enc_any"] = g["first_enc_row"].max()
    return out.reset_index()


# --------------------------------------------------------------------------- ping windows
def window_stats(con, eps: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Label-free +/-6 h stats per (episode, ship, window) from the ship's OWN track.

    E6: nav_status is only ever compared to 2 (never used as the sentinel 15). E7: exact
    (ship_id, ts) duplicates are collapsed once into a temp table before any aggregation.
    Also returns the per-ship nearest-port map used for the toward-port bearing feature.
    """
    files = ", ".join(f"'{f.as_posix()}'" for f in PINGS)
    con.execute(f"""
        CREATE TEMP TABLE p_dedup AS
        SELECT ship_id, ts, lat, lon, sog, cog, nav_status, dist_shore_km
        FROM (SELECT *, row_number() OVER (PARTITION BY ship_id, ts ORDER BY lat, lon) AS rn
              FROM read_parquet([{files}]))
        WHERE rn = 1 AND lat IS NOT NULL AND lon IS NOT NULL AND sog IS NOT NULL
    """)
    ships_pos = con.execute("""
        SELECT ship_id, avg(lat) AS lat, avg(lon) AS lon
        FROM p_dedup GROUP BY ship_id ORDER BY ship_id
    """).fetchdf()
    ports = pd.read_csv(REPO / "ports.csv")
    best = []
    for _, pr in ports.iterrows():
        d = haversine_km(ships_pos.lat.to_numpy(), ships_pos.lon.to_numpy(), pr.lat, pr.lon)
        best.append(pd.Series(d, index=ships_pos.ship_id, name=pr.port_id))
    dm = pd.concat(best, axis=1)
    portmap = pd.DataFrame({"ship_id": dm.index,
                            "port_lat": dm.idxmin(axis=1).map(
                                ports.set_index("port_id").lat).to_numpy(),
                            "port_lon": dm.idxmin(axis=1).map(
                                ports.set_index("port_id").lon).to_numpy(),
                            "port_dist_km": dm.min(axis=1).round(3).to_numpy()})
    con.register("port_pw", portmap)
    ep = eps[["eid", "a_ship", "b_ship", "t_start", "t_end"]].copy()
    con.register("ep_pw", ep)
    q = f"""
    WITH ships AS (
      SELECT eid, t_start, t_end, a_ship AS ship_id, 'a' AS role FROM ep_pw
      UNION ALL
      SELECT eid, t_start, t_end, b_ship AS ship_id, 'b' AS role FROM ep_pw
    ),
    j AS (
      SELECT s.eid, s.role, s.ship_id,
             CASE WHEN p.ts < s.t_start THEN 'pre' ELSE 'post' END AS win,
             p.lat, p.lon, p.ts, p.sog, p.cog, p.nav_status, p.dist_shore_km,
             pm.port_lat, pm.port_lon, pm.port_dist_km
      FROM ships s
      JOIN p_dedup p ON p.ship_id = s.ship_id
      JOIN port_pw pm ON pm.ship_id = s.ship_id
      WHERE (p.ts >= s.t_start - {WINDOW_S} AND p.ts < s.t_start)
         OR (p.ts >  s.t_end   AND p.ts <= s.t_end + {WINDOW_S})
    ),
    g0 AS (
      SELECT eid, role, ship_id, win,
             count(*) AS n,
             avg(sog) AS sog_mean,
             min(sog) AS sog_min,
             avg(CASE WHEN sog <= 1.0 THEN 1.0 ELSE 0.0 END) AS sog_le1_frac,
             avg(CASE WHEN nav_status = 2 THEN 1.0 ELSE 0.0 END) AS nav2_frac,
             avg(dist_shore_km) AS dsh_mean,
             avg(sin(radians(cog))) AS cog_sin,
             avg(cos(radians(cog))) AS cog_cos,
             avg(CASE WHEN port_dist_km <= {PORT_RADIUS_KM}
                       AND cos(radians(cog) - atan2(
                             sin(radians(port_lon - lon)) * cos(radians(port_lat)),
                             cos(radians(lat)) * sin(radians(port_lat))
                               - sin(radians(lat)) * cos(radians(port_lat))
                               * cos(radians(port_lon - lon)))) > 0.707
                      THEN 1.0 ELSE 0.0 END) AS toward_port_frac,
             first(lat ORDER BY ts) AS lat_first, first(lon ORDER BY ts) AS lon_first,
             last(lat ORDER BY ts) AS lat_last,  last(lon ORDER BY ts) AS lon_last
      FROM j GROUP BY eid, role, ship_id, win
    )
    SELECT eid, role, ship_id, win, n, sog_mean, sog_min, sog_le1_frac, nav2_frac, dsh_mean,
           cog_sin, cog_cos, toward_port_frac,
           2 * 6371.0 * asin(sqrt(least(1.0,
               pow(sin(radians(lat_last - lat_first) / 2), 2)
             + cos(radians(lat_first)) * cos(radians(lat_last))
             * pow(sin(radians(lon_last - lon_first) / 2), 2)))) AS disp_km
    FROM g0 ORDER BY eid, role, win
    """
    w = con.execute(q).fetchdf()
    con.unregister("ep_pw")
    con.unregister("port_pw")
    con.execute("DROP TABLE p_dedup")
    if w.empty:
        raise RuntimeError("window stats came back empty")
    return w, portmap


WIN_METRICS = ["n", "sog_mean", "sog_min", "sog_le1_frac", "nav2_frac", "dsh_mean",
               "toward_port_frac", "disp_km"]


def symmetric_window_features(w: pd.DataFrame) -> pd.DataFrame:
    """Collapse (episode, ship, win) stats into symmetric per-episode pair features."""
    full = pd.MultiIndex.from_product([("pre", "post"), ("a", "b")])
    out = pd.DataFrame(index=pd.Index(np.sort(w.eid.unique()), name="eid"))
    for m in WIN_METRICS + ["cog_sin", "cog_cos"]:
        p1 = w.pivot_table(index="eid", columns=["win", "role"], values=m, aggfunc="first")
        p1 = p1.reindex(columns=full)
        for wi in ("pre", "post"):
            for r in ("a", "b"):
                out[f"{m}_{r}_{wi}"] = p1[(wi, r)].to_numpy(dtype=float)
    for wi in ("pre", "post"):
        for m in WIN_METRICS:
            a, b = out[f"{m}_a_{wi}"], out[f"{m}_b_{wi}"]
            out[f"{m}_{wi}_lo"] = np.minimum(a, b)
            out[f"{m}_{wi}_hi"] = np.maximum(a, b)
        ra, rb = out[f"cog_sin_a_{wi}"], out[f"cog_sin_b_{wi}"]
        ca, cb = out[f"cog_cos_a_{wi}"], out[f"cog_cos_b_{wi}"]
        out[f"cog_align_{wi}"] = np.cos(np.arctan2(ra, ca) - np.arctan2(rb, cb))
        out[f"cog_R_{wi}_lo"] = np.minimum(np.hypot(ra, ca), np.hypot(rb, cb))
        out[f"cog_R_{wi}_hi"] = np.maximum(np.hypot(ra, ca), np.hypot(rb, cb))
    # per-ship shore-distance drop (pre minus post): the towed/drifting vessel often ends
    # closer to shore; reported as the pair envelope (lo = the ship that moved shoreward most)
    pre_a, post_a = out["dsh_mean_a_pre"], out["dsh_mean_a_post"]
    pre_b, post_b = out["dsh_mean_b_pre"], out["dsh_mean_b_post"]
    drop_a, drop_b = pre_a - post_a, pre_b - post_b
    out["dsh_drop_lo"] = np.minimum(drop_a, drop_b)
    out["dsh_drop_hi"] = np.maximum(drop_a, drop_b)
    return out.reset_index()


def pair_window_features(sym: pd.DataFrame, eps: pd.DataFrame) -> pd.DataFrame:
    """Aggregate the symmetric per-episode window features to the pair level (mean + min)."""
    m = eps[["eid", "pair"]].merge(sym, on="eid", how="left")
    g = m.groupby("pair", sort=True)
    cols = {}
    for c in sym.columns:
        if c == "eid":
            continue
        cols[f"{c}_mean"] = g[c].mean()
        cols[f"{c}_min"] = g[c].min()
    out = pd.DataFrame(cols, index=g.size().index)
    drift = (m["sog_mean_pre_lo"] <= 1.0) & (m["sog_mean_pre_hi"] >= 3.0)
    out["drift_pair_frac"] = drift.groupby(m["pair"]).mean()
    return out.reset_index()
# --------------------------------------------------------------------------- statics + stitch
def load_fe2_module():
    path = REPO / "work" / "scripts" / "fe2_encounter.py"
    spec = importlib.util.spec_from_file_location("fe2mod", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def vessel_features(pairs: pd.DataFrame, vessels: pd.DataFrame) -> pd.DataFrame:
    """Static partner one-hots + compatibility flags for both roles (E1-safe registries)."""
    vt = vessels.set_index("ship_id")["vessel_type"]
    ln = vessels.set_index("ship_id")["length_m"]
    a = pairs["a_ship"].map(vt)
    b = pairs["b_ship"].map(vt)
    out = pd.DataFrame(index=pairs.index)
    for v in VTYPES:
        out[f"vt_a_{v}"] = (a == v).astype(float)
        out[f"vt_b_{v}"] = (b == v).astype(float)
    pair_map = {frozenset(("tanker", "bunker")): "tanker_bunker",
                frozenset(("fishing", "reefer")): "fishing_reefer",
                frozenset(("fishing", "tanker")): "fishing_tanker",
                frozenset(("tug", "cargo")): "tug_cargo",
                frozenset(("tug", "tanker")): "tug_tanker"}
    for key, name in pair_map.items():
        out[f"compat_{name}"] = [frozenset((x, y)) == k for x, y, k in zip(a, b, [key] * len(a))]
        out[f"compat_{name}"] = out[f"compat_{name}"].astype(float)
    out["pair_involves_tug"] = ((a == "tug") | (b == "tug")).astype(float)
    out["research_pair"] = ((a == "research") & (b == "research")).astype(float)
    la = pairs["a_ship"].map(ln).to_numpy(dtype=float)
    lb = pairs["b_ship"].map(ln).to_numpy(dtype=float)
    out["len_diff_m"] = np.abs(la - lb)
    return out


def stitch_pair_features(primary: pd.DataFrame, idsw: pd.DataFrame) -> pd.DataFrame:
    """Per-pair identity-swap stitch diagnostics from the FE2 +/-6 h identity pass."""
    m = primary[["eid", "pair"]].merge(
        idsw[["eid", "stitch_gain", "sig_change_a", "sig_change_b", "recip_change",
              "stitch"]], on="eid", how="left")
    m["_abs"] = m["stitch_gain"].abs()
    g = m.groupby("pair", sort=True)
    out = pd.DataFrame(index=g.size().index)
    out["stitch_gain_max_m"] = g["stitch_gain"].max()
    out["stitch_gain_min_m"] = g["stitch_gain"].min()
    out["stitch_gain_abs_max_m"] = g["_abs"].max()
    out["sig_change_a_any"] = g["sig_change_a"].max().astype(float)
    out["sig_change_b_any"] = g["sig_change_b"].max().astype(float)
    out["recip_change_any"] = g["recip_change"].max().astype(float)
    out["stitch_any"] = g["stitch"].max().astype(float)
    return out.reset_index()


# --------------------------------------------------------------------------- gate + relativise
def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return np.nan
    grid = np.unique(np.concatenate([a, b]))
    if len(grid) > 4000:
        grid = np.quantile(grid, np.linspace(0, 1, 4000))
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def psi_stat(a: np.ndarray, b: np.ndarray, bins: int = 10) -> float:
    a = a[np.isfinite(a)]
    b = b[np.isfinite(b)]
    if len(a) < 20 or len(b) < 20:
        return np.nan
    qs = np.quantile(np.concatenate([a, b]), np.linspace(0, 1, bins + 1))
    qs = np.unique(qs)
    if len(qs) < 3:
        return 0.0
    pa = np.histogram(a, bins=qs)[0] / len(a)
    pb = np.histogram(b, bins=qs)[0] / len(b)
    pa = np.clip(pa, 1e-6, None)
    pb = np.clip(pb, 1e-6, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def build_manifest(X: pd.DataFrame, as_mask: np.ndarray) -> pd.DataFrame:
    """Edge-feature gate, mirroring the FE2 rule at edge scale (documented adaptation).

    KS >= 0.20 -> DROP (region proxy); 0.10 <= KS < 0.20 -> RELATIVISE (fold quantile rank);
    else KEEP. Edge-level degeneracy (the FE2 65,000-ship counts do not transfer to 4,560
    edges): a column with < 20 valid edges, <= 5 non-zero edges, or a <= 2-value flag with
    <= 10 non-zero edges cannot be learned from 1,046 training edges and is DROPped. All
    counts are taken on != 0 (same rule FE2-FIX 2.1 fixed).
    """
    rows = []
    for c in X.columns:
        col = X[c].astype(float)
        a = col.to_numpy()[as_mask]
        b = col.to_numpy()[~as_mask]
        ks = ks_stat(a, b)
        psi = psi_stat(a, b)
        v = col.to_numpy()
        valid = int(np.isfinite(v).sum())
        nz = int((np.nan_to_num(v, nan=0.0) != 0).sum())
        nuniq = int(pd.Series(v).dropna().nunique())
        rows.append(dict(feature=c, ks=round(ks, 4) if np.isfinite(ks) else "",
                         psi=round(psi, 4) if np.isfinite(psi) else "",
                         as_nan_frac=round(float(np.mean(~np.isfinite(a))), 4),
                         bb_nan_frac=round(float(np.mean(~np.isfinite(b))), 4),
                         n_valid=valid, n_nonzero=nz, n_unique=nuniq))
    man = pd.DataFrame(rows)
    ks = pd.to_numeric(man["ks"], errors="coerce")
    man["decision"] = np.where(ks.isna(), "KEEP",
                               np.where(ks >= 0.20, "DROP",
                                        np.where(ks >= 0.10, "RELATIVISE", "KEEP")))
    degen = ((man["n_valid"] < 20) | (man["n_nonzero"] <= 5)
             | ((man["n_unique"] <= 2) & (man["n_nonzero"] <= 10)))
    man.loc[degen, "decision"] = "DROP"
    man["note"] = np.where(
        man["decision"] == "DROP",
        np.where(~degen, "region proxy (KS >= 0.20) -> never a model input",
                 "degenerate at edge scale (< 20 valid / <= 5 non-zero / <=2-value flag with "
                 "<= 10 non-zero) -> cannot be learned"),
        np.where(man["decision"] == "RELATIVISE",
                 "sea-dependent (0.10 <= KS < 0.20) -> fold quantile-rank only",
                 "stable AS vs BB at edge level (KS < 0.10)"))
    return man[["feature", "decision", "ks", "psi", "as_nan_frac", "bb_nan_frac",
                "n_valid", "n_nonzero", "n_unique", "note"]]


def rel_transform(col: np.ndarray, domain: np.ndarray, ref0: np.ndarray,
                  ref1: np.ndarray) -> np.ndarray:
    """Quantile-rank into [0,1]; mirrors fe1.fold_relativise exactly (NaN -> q[0] -> 0.0)."""
    vals = np.full(len(col), np.nan)
    for d, ref in ((0, ref0), (1, ref1)):
        is_d = domain == d
        r = ref[np.isfinite(ref)]
        if len(r) < 10 or np.nanmax(r) == np.nanmin(r):
            vals[is_d] = 0.5
            continue
        q = np.quantile(r, np.linspace(0.0, 1.0, 101))
        q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12
        vals[is_d] = np.interp(np.nan_to_num(col[is_d], nan=q[0]), q, np.linspace(0.0, 1.0, 101))
    return vals


def edge_relativise_for(X: pd.DataFrame, rel_cols: list[str], domain: np.ndarray,
                        folds: np.ndarray, train_edge: np.ndarray,
                        k: int | None) -> pd.DataFrame:
    """Fold-fitted, label-free quantile-rank for RELATIVISE edge features.

    Fold k: the AS reference is the fold's TRAINING edges (folds != k) and the BB reference is
    the whole label-free BB edge pool -- exactly the fe1.fold_relativise convention, applied to
    ALL rows so that a fold's training and validation rows share one consistent transform and a
    validation edge's own fold never contributes to its reference (E2). Full fit (k=None): the
    AS reference is every train edge.
    """
    out = X.copy()
    if k is None:
        sel0 = train_edge & (domain == 0)
    else:
        sel0 = train_edge & (domain == 0) & (folds != k)
    for f in rel_cols:
        col = X[f].to_numpy(dtype=float)
        out[f] = rel_transform(col, domain, col[sel0], col[domain == 1])
    return out


# --------------------------------------------------------------------------- labels + models
def edge_labels(pairs: pd.DataFrame, lab: pd.Series, cls: str, mode: str) -> np.ndarray:
    """Edge target for one class. STRICT (spec): BOTH endpoints labelled `cls`.
    LOOSE (sensitivity only, never shipped): at least one endpoint labelled `cls`."""
    la = pairs["a_ship"].map(lab)
    lb = pairs["b_ship"].map(lab)
    if mode == "strict":
        return ((la == cls) & (lb == cls)).to_numpy(dtype=int)
    return ((la == cls) | (lb == cls)).to_numpy(dtype=int)


def pr_at(y: np.ndarray, prob: np.ndarray, thr: float) -> dict:
    pred = prob >= thr
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    fn = int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    return dict(n_pred=int(pred.sum()), tp=tp, precision=round(prec, 4), recall=round(rec, 4))


def topk_metrics(y: np.ndarray, prob: np.ndarray, ks: list[int]) -> dict:
    order = np.argsort(-prob, kind="mergesort")
    out = {}
    for k in ks:
        k = min(k, len(y))
        sel = order[:k]
        tp = int((y[sel] == 1).sum())
        out[f"top{k}_precision"] = round(tp / k, 4) if k else np.nan
        out[f"top{k}_recall"] = round(tp / int((y == 1).sum()), 4) if (y == 1).sum() else np.nan
    return out


def evaluate_detector(name: str, definition: str, cls: str, y: np.ndarray, oof: np.ndarray,
                      folds: np.ndarray, thresholds=(0.5, 0.3, 0.2, 0.1)) -> tuple[dict, list]:
    """OOF metrics for one detector: overall + per fold. AP undefined without positives."""
    n_pos = int((y == 1).sum())
    row = dict(detector=name, definition=definition, cls=cls, n_edges=len(y), n_pos=n_pos)
    if n_pos == 0:
        row.update(ap=np.nan, note="NOT TRAINABLE: 0 positive edges")
        return row, []
    row["ap"] = round(float(average_precision_score(y, oof)), 4)
    ks = sorted({n_pos, 3 * n_pos, 10, 25, 50})
    row.update(topk_metrics(y, oof, ks))
    for t in thresholds:
        m = pr_at(y, oof, t)
        row[f"p{int(t * 100)}_precision"] = m["precision"]
        row[f"p{int(t * 100)}_recall"] = m["recall"]
        row[f"p{int(t * 100)}_n_pred"] = m["n_pred"]
    fold_rows = []
    for k in sorted(np.unique(folds)):
        m = folds == k
        fk = dict(detector=name, definition=definition, cls=cls, fold=int(k),
                  n_edges=int(m.sum()), n_pos=int((y[m] == 1).sum()))
        if fk["n_pos"]:
            fk["ap"] = round(float(average_precision_score(y[m], oof[m])), 4)
            fk.update(topk_metrics(y[m], oof[m], [fk["n_pos"]]))
        else:
            fk["ap"] = np.nan
            fk["note"] = "no positive edge in this fold"
        fold_rows.append(fk)
    aps = [f["ap"] for f in fold_rows if np.isfinite(f.get("ap", np.nan))]
    row["ap_fold_min"] = round(min(aps), 4) if aps else np.nan
    row["ap_fold_max"] = round(max(aps), 4) if aps else np.nan
    return row, fold_rows


def ship_scores(edges: pd.DataFrame, prob_by_pair: pd.Series, splits: pd.Series) -> pd.DataFrame:
    """Per-ship detector scores: max/sum over the ship's edges (undirected, symmetric).

    Reciprocity from predicted probabilities only: one probability per unordered pair, expanded
    to both roles, so both endpoints always read the SAME value for the same edge.
    """
    fwd = pd.DataFrame({"ship": edges["a_ship"], "pair": edges["pair"],
                        "prob": edges["pair"].map(prob_by_pair).to_numpy()})
    rev = pd.DataFrame({"ship": edges["b_ship"], "pair": edges["pair"],
                        "prob": edges["pair"].map(prob_by_pair).to_numpy()})
    both = pd.concat([fwd, rev], ignore_index=True)
    if len(both) != 2 * len(edges):
        raise RuntimeError("role expansion is not exactly 2 x edges")
    g = both.groupby("ship", sort=True)
    out = pd.DataFrame({"n_edges": g.size(),
                        "score_max": g["prob"].max(), "score_sum": g["prob"].sum()})
    return out.reindex(pd.Index(np.asarray(splits), name="ship_id"))


def main() -> int:
    t0 = time.time()
    FEAT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    banner("PAIRWISE - identity_swap stitch / rescue_assist tow / 4-class edge classifier")
    p(f"repo  : {REPO}")
    p("labels: train_labels.csv read as EDGE TARGET + evaluation reference for TRAIN ships only")
    p("        (W-PAIR-1; partner labels never features; no label column in any shipped feature)")
    p(f"seed  : {SEED}")

    con = duckdb.connect()
    con.execute("set threads = 1")  # deterministic aggregation order (same rule as FE1/FE2)

    # ---------------------------------------------------------------- 1. edges from episodes
    banner("1. edge dataset from the label-free FE2 episode table (primary = 1 km)")
    eps_all = pd.read_parquet(EPISODES)
    primary = eps_all[eps_all.thr == PRIMARY].sort_values(
        ["pair", "t_start"], kind="mergesort").reset_index(drop=True)
    primary["eid"] = np.arange(len(primary))
    p(f"  episodes total {len(eps_all):,}; primary 1 km episodes {len(primary):,}")
    edges = pair_aggregates(primary)
    if not (edges.a_ship < edges.b_ship).all():
        raise RuntimeError("pair keys are not canonical (a_ship < b_ship)")
    p(f"  unique 1 km pairs = {len(edges):,} (canonical, undirected)")
    edges = edges.merge(threshold_context(eps_all, edges["pair"]), on="pair", how="left")
    edges = edges.merge(gap_features(primary), on="pair", how="left")

    banner("2. label-free +/-6 h ping windows around every 1 km episode (E6/E7 respected)")
    w, portmap = window_stats(con, primary)
    p(f"  window rows: {len(w):,} over {primary.eid.nunique():,} episodes x 2 ships x 2 windows")
    sym = symmetric_window_features(w)
    edges = edges.merge(pair_window_features(sym, primary), on="pair", how="left")

    banner("3. identity-swap stitch diagnostics (FE2 identity pass, reused verbatim)")
    fe2 = load_fe2_module()
    idsw = fe2.identity_swap_pass(con, primary)
    if len(idsw) != len(primary):
        raise RuntimeError(f"identity pass scored {len(idsw)} of {len(primary)} episodes")
    p(f"  stitch > 0 episodes: {int(idsw.stitch.sum()):,} · reciprocal signature change: "
      f"{int(idsw.recip_change.sum()):,} · median |stitch_gain| = "
      f"{float(idsw.stitch_gain.abs().median()):.3f} m")
    edges = edges.merge(stitch_pair_features(primary, idsw), on="pair", how="left")

    banner("4. static registries + alignment (E1-safe: time-invariant vessel table only)")
    vessels = pd.read_csv(REPO / "vessels.csv", usecols=["ship_id", "vessel_type", "length_m"])
    edges = pd.concat([edges, vessel_features(edges, vessels)], axis=1)
    base = pd.read_parquet(BASE_PARQUET, columns=["ship_id", "split", "domain"])
    split_of = base.set_index("ship_id")["split"]
    domain_of = base.set_index("ship_id")["domain"]
    edges["domain"] = edges["a_ship"].map(domain_of).astype(int).to_numpy()
    dom_b = edges["b_ship"].map(domain_of).astype(int).to_numpy()
    if not (edges["domain"].to_numpy() == dom_b).all():
        raise RuntimeError("cross-sea edge found (AS/BB pairs do not exist in this data)")
    sp_a = edges["a_ship"].map(split_of).to_numpy()
    sp_b = edges["b_ship"].map(split_of).to_numpy()
    n_train_bb = int(((sp_a == "train") & (sp_b != "train")).sum()
                     + ((sp_a != "train") & (sp_b == "train")).sum())
    p(f"  train<->BB edges: {n_train_bb} (measured; training uses train<->train pairs only)")
    if n_train_bb:
        raise RuntimeError("train<->BB edge found; the fold design assumes none")

    fold_map = pd.read_csv(FOLDS).set_index("ship_id")["fold"]
    fa = edges["a_ship"].map(fold_map)
    fb = edges["b_ship"].map(fold_map)
    tt = fa.notna() & fb.notna()
    if not (fa[tt] == fb[tt]).all():
        raise RuntimeError("C1 folds split an encounter pair across folds (E3 violation)")
    edges["fold"] = fa  # INTERNAL ONLY: fold assignment is label-stratified, never shipped
    p(f"  train<->train edges: {int(tt.sum()):,}, all endpoints share one C1 fold: "
      f"{bool((fa[tt] == fb[tt]).all())}")

    # ---------------------------------------------------------------- 5. gate
    banner("5. edge-feature gate (KS/PSI AS-vs-BB + edge-scale degeneracy, mirroring FE2)")
    ID_COLS = ["pair", "a_ship", "b_ship", "domain", "fold"]
    feat_cols = [c for c in edges.columns if c not in ID_COLS]
    X = edges[feat_cols].astype(float)
    as_mask = (edges["domain"] == 0).to_numpy()
    man = build_manifest(X, as_mask)
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    rel = man.loc[man.decision == "RELATIVISE", "feature"].tolist()
    drop = man.loc[man.decision == "DROP", "feature"].tolist()
    p(f"  KEEP={len(keep)} RELATIVISE={len(rel)} DROP={len(drop)} (of {len(feat_cols)} raw)")
    p("  RELATIVISE: " + (", ".join(rel) if rel else "none"))
    p("  DROP (top by KS): " + ", ".join(
        man.loc[man.decision == "DROP"].sort_values("ks", ascending=False).head(8)["feature"]))
    man.to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    if rel:
        # post-transform KS must collapse; report it for the audit
        Xt = edge_relativise_for(X, rel, edges["domain"].to_numpy(),
                                 edges["fold"].fillna(-1).to_numpy(), tt.to_numpy(), None)
        ks_after = {c: ks_stat(Xt[c].to_numpy()[as_mask], Xt[c].to_numpy()[~as_mask])
                    for c in rel}
        p("  post-transform KS: " + ", ".join(f"{c}={v:.4f}" for c, v in ks_after.items()))

    # ---------------------------------------------------------------- 6. labels
    banner("6. edge targets (TRAIN-only; strict = BOTH endpoints labelled, per spec)")
    lab = pd.read_csv(REPO / "train_labels.csv").set_index("ship_id")["label"]
    train_edges = edges[tt.to_numpy()].reset_index(drop=True)
    lab_counts = {c: int((lab == c).sum()) for c in CLASSES}
    p("  train ships per class: " + ", ".join(f"{c}={n}" for c, n in lab_counts.items()))
    strict = {c: edge_labels(train_edges, lab, c, "strict") for c in CLASSES}
    loose = {c: edge_labels(train_edges, lab, c, "loose") for c in CLASSES}
    p("  strict positive edges: " + ", ".join(f"{c}={int(strict[c].sum())}" for c in CLASSES))
    p("  loose  positive edges (sensitivity only): "
      + ", ".join(f"{c}={int(loose[c].sum())}" for c in CLASSES))

    # ---------------------------------------------------------------- 7. OOF detectors
    banner("7. group-aware OOF detectors (C1 folds; class-balanced LightGBM, SEED=20261210)")
    folds_tr = train_edges["fold"].to_numpy(dtype=int)
    dom_all = edges["domain"].to_numpy()
    metric_rows, fold_rows = [], []
    oof_by_class, full_by_class = {}, {}
    base_X = X[keep].copy()
    for cls in CLASSES:
        y = strict[cls]
        if y.sum() == 0:
            row = dict(detector=cls, definition="both_endpoints", cls=cls,
                       n_edges=len(y), n_pos=0, ap=np.nan,
                       note="NOT TRAINABLE: 0 positive edges at every threshold")
            metric_rows.append(row)
            ships_with_edge = set(pd.concat([edges["a_ship"], edges["b_ship"]]))
            n_cls_edge = int(sum(1 for s in lab[lab == cls].index if s in ships_with_edge))
            p(f"  {cls}: NOT TRAINABLE (0 positive edges; ships labelled {cls} with >=1 edge: "
              f"{n_cls_edge} of {int((lab == cls).sum())})")
            continue
        oof = np.zeros(len(y))
        for k in sorted(np.unique(folds_tr)):
            va = folds_tr == k
            Xk = edge_relativise_for(X, rel, dom_all, edges["fold"].to_numpy(), tt.to_numpy(), k)
            Xtr = Xk.loc[X.index[tt.to_numpy()], keep + rel].to_numpy(dtype=float)[~va]
            Xva = Xk.loc[X.index[tt.to_numpy()], keep + rel].to_numpy(dtype=float)[va]
            clf = fit_lgb(Xtr, y[~va], balanced_weights(y[~va]))
            oof[va] = clf.predict_proba(Xva)[:, 1]
        oof_by_class[cls] = oof
        row, frows = evaluate_detector(cls, "both_endpoints", cls, y, oof, folds_tr)
        metric_rows.append(row)
        fold_rows.extend(frows)
        p(f"  {cls}: n_pos={int(y.sum())} OOF AP={row['ap']} "
          f"top{int(y.sum())}_P={row.get(f'top{int(y.sum())}_precision')} "
          f"p30 P/R={row.get('p30_precision')}/{row.get('p30_recall')}")
        # sensitivity only (never shipped): one-endpoint definition
        yl = loose[cls]
        if yl.sum() > 0 and not np.array_equal(yl, y):
            oofl = np.zeros(len(yl))
            for k in sorted(np.unique(folds_tr)):
                va = folds_tr == k
                Xk = edge_relativise_for(X, rel, dom_all, edges["fold"].to_numpy(),
                                         tt.to_numpy(), k)
                Xtr = Xk.loc[X.index[tt.to_numpy()], keep + rel].to_numpy(dtype=float)[~va]
                Xva = Xk.loc[X.index[tt.to_numpy()], keep + rel].to_numpy(dtype=float)[va]
                clf = fit_lgb(Xtr, yl[~va], balanced_weights(yl[~va]))
                oofl[va] = clf.predict_proba(Xva)[:, 1]
            srow, sfrows = evaluate_detector(cls, "one_endpoint_sensitivity", cls, yl, oofl,
                                             folds_tr)
            srow["note"] = "SENSITIVITY ONLY - not shipped as a score column"
            metric_rows.append(srow)
            fold_rows.extend(sfrows)
            p(f"  {cls} [sensitivity, one endpoint]: n_pos={int(yl.sum())} OOF AP={srow['ap']}")

    # ---------------------------------------------------------------- 8. full fit + ship scores
    banner("8. full fit on all train edges -> per-ship scores (train = OOF, BB = full fit)")
    Xfull = edge_relativise_for(X, rel, dom_all, edges["fold"].to_numpy(), tt.to_numpy(), None)
    Xtr_full = Xfull.loc[X.index[tt.to_numpy()], keep + rel].to_numpy(dtype=float)
    Xall_full = Xfull.loc[:, keep + rel].to_numpy(dtype=float)
    prob_edge = {}
    for cls in CLASSES:
        y = strict[cls]
        if y.sum() == 0:
            continue
        clf = fit_lgb(Xtr_full, y, balanced_weights(y))
        p_all = clf.predict_proba(Xall_full)[:, 1]
        pe = p_all.copy()
        pe[tt.to_numpy()] = oof_by_class[cls]  # train ships are scored OOF, never in-sample
        prob_edge[cls] = pe
    ship_ids = base["ship_id"]
    scores = pd.DataFrame({"ship_id": ship_ids})
    scores["split"] = scores["ship_id"].map(split_of).to_numpy()
    any_edge = pd.Series(0, index=scores.index)
    for cls in CLASSES:
        if cls in prob_edge:
            sc = ship_scores(edges, pd.Series(prob_edge[cls], index=edges["pair"]), ship_ids)
            any_edge = any_edge + (sc["n_edges"].fillna(0) > 0).astype(int)
            scores[f"{cls}_max"] = sc["score_max"].to_numpy()
            scores[f"{cls}_sum"] = sc["score_sum"].to_numpy()
        else:
            scores[f"{cls}_max"] = np.nan
            scores[f"{cls}_sum"] = np.nan
    scores["n_edges"] = (ship_ids.map(
        pd.concat([edges["a_ship"], edges["b_ship"]]).value_counts()).fillna(0).astype(int).to_numpy())
    scores["score_source"] = np.where(scores["split"] == "train", "oof", "full_fit_bb")
    if (any_edge > 1).any():
        raise RuntimeError("n_edges bookkeeping mismatch")
    p(f"  ships with >=1 edge: {int((scores.n_edges > 0).sum()):,} of {len(scores):,}")

    # reciprocity: one probability per unordered pair, identical for both endpoints
    for cls, pe in prob_edge.items():
        pmap = pd.Series(pe, index=edges["pair"])
        fwd = edges["pair"].map(pmap)
        rev = edges["pair"].map(pmap)  # same row by construction; assert the frame agrees
        if not np.array_equal(fwd.to_numpy(), rev.to_numpy()):
            raise RuntimeError(f"reciprocity broken for {cls}")
    p("  reciprocity: every edge carries ONE probability, expanded identically to both roles")

    # ---------------------------------------------------------------- 9. artifacts
    banner("9. artifacts + validation")
    edges_out = edges[["pair", "a_ship", "b_ship", "domain"] + feat_cols].copy()
    edges_out.to_parquet(EDGES_PARQUET, index=False, compression="zstd")
    bad = [c for c in edges_out.columns
           if c.lower() in ("label", "y", "target", "fold") or c.startswith("y_")]
    if bad:
        raise RuntimeError(f"label-derived columns in the edge artifact: {bad}")
    scores.to_parquet(SCORES_PARQUET, index=False, compression="zstd")
    bad = [c for c in scores.columns
           if c.lower() in ("label", "y", "target", "fold") or c.startswith("y_")]
    if bad:
        raise RuntimeError(f"label-derived columns in the score artifact: {bad}")
    met = pd.DataFrame(metric_rows)
    met.to_csv(METRICS_CSV, index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(FOLD_CSV, index=False, lineterminator="\n")
    cov = met[["detector", "definition", "n_pos"]].copy()
    cov_rows = []
    for _, r in met.iterrows():
        for t in (50, 30, 20, 10):
            if f"p{t}_precision" in r and pd.notna(r.get(f"p{t}_precision")):
                cov_rows.append(dict(detector=r["detector"], definition=r["definition"],
                                     threshold=t / 100, n_pos=r["n_pos"],
                                     n_pred=r[f"p{t}_n_pred"], precision=r[f"p{t}_precision"],
                                     recall=r[f"p{t}_recall"]))
    pd.DataFrame(cov_rows).to_csv(COVERAGE_CSV, index=False, lineterminator="\n")
    # per-ship top-score distributions
    srows = []
    for cls in CLASSES:
        col = f"{cls}_max"
        for sp in ("train", "unlabelled", "test"):
            v = scores.loc[scores.split == sp, col].dropna()
            r = dict(cls=cls, split=sp, n_ships=int(len(v)))
            if len(v):
                r.update(q50=round(float(v.quantile(0.5)), 4),
                         q90=round(float(v.quantile(0.9)), 4),
                         q99=round(float(v.quantile(0.99)), 4), max=round(float(v.max()), 4),
                         n_ge_05=int((v >= 0.5).sum()), n_ge_03=int((v >= 0.3).sum()))
            srows.append(r)
    pd.DataFrame(srows).to_csv(SCORE_SUMMARY_CSV, index=False, lineterminator="\n")
    # per-class ship-level view: does the edge detector actually rank the labelled ships?
    ships_with_edge = set(pd.concat([edges["a_ship"], edges["b_ship"]]))
    prows = []
    for cls in CLASSES:
        col = f"{cls}_max"
        labelled = lab[lab == cls].index
        with_edge = [s for s in labelled if s in ships_with_edge]
        r = dict(cls=cls, n_ships_labelled=int(len(labelled)),
                 n_labelled_with_edge=len(with_edge),
                 n_strict_pos_edges=int(strict[cls].sum()),
                 n_loose_pos_edges=int(loose[cls].sum()),
                 edge_ap=met.loc[(met.detector == cls) & (met.definition == "both_endpoints"),
                                 "ap"].iloc[0] if len(met) else np.nan)
        if with_edge:
            v = scores.set_index("ship_id").loc[with_edge, col]
            r["ship_recall_p50"] = round(float((v >= 0.5).mean()), 4)
            r["ship_recall_p30"] = round(float((v >= 0.3).mean()), 4)
            r["ship_recall_p10"] = round(float((v >= 0.1).mean()), 4)
        # precision proxy at ship level (train ships only): of the ships the detector flags,
        # how many carry the label?
        flagged = scores[(scores[col] >= 0.5) & (scores.split == "train")]["ship_id"]
        r["n_train_flagged_p50"] = int(len(flagged))
        r["ship_precision_p50"] = round(float(lab.reindex(flagged).eq(cls).mean()), 4) \
            if len(flagged) else np.nan
        prows.append(r)
    pd.DataFrame(prows).to_csv(PER_CLASS_CSV, index=False, lineterminator="\n")
    p(pd.DataFrame(prows).to_string(index=False))
    # stitch diagnostics (per pair, only pairs with any finite diagnostic)
    st = edges[["pair", "a_ship", "b_ship", "stitch_gain_max_m", "stitch_gain_min_m",
                "stitch_gain_abs_max_m", "sig_change_a_any", "sig_change_b_any",
                "recip_change_any", "stitch_any"]].copy()
    st.to_csv(STITCH_CSV, index=False, lineterminator="\n")
    # edge-level OOF probs + TRAIN y: reports/ only, gitignored (regenerable)
    oof_df = train_edges[["pair", "a_ship", "b_ship", "fold"]].copy()
    for cls in CLASSES:
        oof_df[f"y_strict_{cls}"] = strict[cls]
        if cls in oof_by_class:
            oof_df[f"oof_{cls}"] = np.round(oof_by_class[cls], 8)
        if cls in prob_edge:
            oof_df[f"full_{cls}"] = np.round(prob_edge[cls][tt.to_numpy()], 8)
    oof_df.to_parquet(OOF_PARQUET, index=False, compression="zstd")

    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(len(edges_out) == len(edges) and edges_out["pair"].is_unique,
        f"edge dataset: {len(edges_out)} unique canonical pairs")
    chk("fold" not in edges_out.columns and "label" not in " ".join(edges_out.columns).lower(),
        "edge artifact carries no fold/label column")
    chk(len(scores) == 65000 and scores["ship_id"].is_unique,
        "ship scores cover all 65,000 ships, unique")
    chk(scores["n_edges"].sum() == 2 * len(edges),
        f"n_edges sums to 2 x edges ({int(scores['n_edges'].sum())} = {2 * len(edges)})")
    trained = keep + rel
    chk(not (set(drop) & set(trained)), f"DROP guard: 0 of {len(drop)} DROP features trained")
    chk(len(trained) == len(keep) + len(rel),
        f"trained column count = {len(trained)} == {len(keep)} KEEP + {len(rel)} RELATIVISE")
    for cls, pe in prob_edge.items():
        chk(float(np.nanmax(pe)) <= 1.0 + 1e-9 and float(np.nanmin(pe)) >= -1e-9,
            f"{cls} edge probabilities within [0, 1]")
        chk(abs(pe[tt.to_numpy()] - oof_by_class[cls]).max() == 0,
            f"{cls}: train-edge scores are the OOF values, never the in-sample fit")
    chk(bool(np.isnan(scores["identity_swap_max"].to_numpy()).all()
             if "identity_swap_max" in scores else True),
        "identity_swap scores are NaN (detector not trainable: 0 positive edges)")
    p(f"  [INFO] edge feature count: {len(feat_cols)} raw -> {len(trained)} trained "
      f"(KEEP {len(keep)} + REL {len(rel)}); DROP {len(drop)}")
    p(f"  [INFO] positive-edge supply (strict): "
      + ", ".join(f"{c}={int(strict[c].sum())}" for c in CLASSES))

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    p(f"\nlog written: {LOG_PATH.relative_to(REPO)}")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

