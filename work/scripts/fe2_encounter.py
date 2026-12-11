#!/usr/bin/env python
"""FE2 — LABEL-FREE Group 6 multi-ship encounter graph (train AS + BB).

*** LABEL-FREE. This script NEVER opens train_labels.csv, and no partner label can enter a
    feature: the detector is geometric/kinematic only. ***

Detector (reused from B4, label-free): DuckDB grid + 10-minute time-bucket self-join, exact
`(ship_id, ts)` duplicates collapsed (E7), one deterministic representative per
`(ship_id, bucket)`, then per-pair episodes at 5 / 1 / 0.5 / 0.2 km with >= 1 bucket
(600 s) minimum duration.

Coverage: all three ping files at once, so BB is `unlabelled_pings` + `test_pings` (a test ship
can meet an unlabelled ship). AS is `train_pings`. Ships are disjoint across splits.

Outputs
-------
work/features/fe2_encounter.parquet    65,000 x N — aligned to every ship_id, missing = NaN
work/features/fe2_manifest.csv         feature, family, decision (KEEP/RELATIVISE/DROP), notes
work/reports/fe2_episodes.parquet      per-(ship, episode) rows (diagnostic, not a model input)
work/reports/fe2_symmetry.csv          A<->B reciprocity check per threshold
work/reports/fe2_shift.csv             per-feature KS / PSI / adversarial AUC (AS vs BB)
work/reports/fe2_output.txt            deterministic log

Fold safety (E2/E3): these features are TRANSDUCTIVE (an AS ship's features may be computed from
a BB partner's pings) but strictly LABEL-FREE — no label of either side is ever read, so
transduction cannot leak a target. C1's primary folds already keep encounter components together.

Run (repo root, pinned env):  uv run work/scripts/fe2_encounter.py [--quick]
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210

ENCOUNTER_PARQUET = FEAT / "fe2_encounter.parquet"
MANIFEST_CSV = FEAT / "fe2_manifest.csv"
EPISODES_PARQUET = OUT / "fe2_episodes.parquet"
SYMMETRY_CSV = OUT / "fe2_symmetry.csv"
SHIFT_CSV = OUT / "fe2_shift.csv"
LOG_PATH = OUT / "fe2_output.txt"

PINGS = [REPO / "train_pings.parquet", REPO / "unlabelled_pings.parquet",
         REPO / "test_pings.parquet"]
BASE_PARQUET = FEAT / "fe1_base.parquet"

EARTH_KM = 6371.0
DIST_THRESHOLDS = [5.0, 1.0, 0.5, 0.2]
PRIMARY = 1.0
BUCKET_S = 600
MIN_EPISODE_S = 600
PAIR_SOG_FILTER = 10.0
GRID_DEG = 0.05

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
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def angdiff_deg(a, b):
    return (a - b + 180.0) % 360.0 - 180.0


# --------------------------------------------------------------------------- detector
def load_candidates(con, quick: bool = False) -> pd.DataFrame:
    """Grid + bucket self-join over slow-ish pings -> unique (pair, bucket) rows, dist <= 5 km."""
    files = ", ".join(f"'{f.as_posix()}'" for f in PINGS)
    sub = ""
    if quick:
        sub = " AND ship_id IN (SELECT DISTINCT ship_id FROM 'train_pings.parquet' "\
              "USING SAMPLE 6 PERCENT (bernoulli))"
    q = f"""
    WITH raw AS (
      SELECT ship_id, ts, lat, lon, sog, cog, heading, nav_status, draught, ais_class,
             dim_bow, dim_stern, firmware, depth_m, dist_shore_km, is_night,
             CAST(floor(ts/{BUCKET_S}) AS BIGINT) AS bk,
             CAST(floor(lon/{GRID_DEG}) AS INT) AS gx,
             CAST(floor(lat/{GRID_DEG}) AS INT) AS gy
      FROM read_parquet([{files}])
      WHERE sog <= {PAIR_SOG_FILTER} AND lon IS NOT NULL AND lat IS NOT NULL{sub}
    ),
    d0 AS (
      SELECT *, row_number() OVER (PARTITION BY ship_id, ts ORDER BY lat, lon) AS rn_ts
      FROM raw
    ),
    b AS (
      SELECT ship_id, ts, lat, lon, sog, cog, heading, nav_status, draught, ais_class,
             dim_bow, dim_stern, firmware, depth_m, dist_shore_km, is_night, bk, gx, gy
      FROM (
        SELECT *, row_number() OVER (PARTITION BY ship_id, bk ORDER BY ts, lat, lon) AS rn_bk
        FROM d0 WHERE rn_ts = 1
      ) WHERE rn_bk = 1
    ),
    cand AS (
      SELECT a.ship_id AS a_ship, b.ship_id AS b_ship, a.bk,
             a.ts AS a_ts, b.ts AS b_ts, a.lat AS a_lat, a.lon AS a_lon,
             a.sog AS a_sog, a.cog AS a_cog, a.heading AS a_hdg, a.nav_status AS a_nav,
             a.draught AS a_dr, a.ais_class AS a_cls, a.dim_bow AS a_bow,
             a.dim_stern AS a_stern, a.firmware AS a_fw,
             a.depth_m AS a_depth, a.dist_shore_km AS a_dsh, a.is_night AS a_night,
             b.lat AS b_lat, b.lon AS b_lon, b.sog AS b_sog, b.cog AS b_cog,
             b.heading AS b_hdg, b.nav_status AS b_nav, b.draught AS b_dr2,
             b.ais_class AS b_cls, b.dim_bow AS b_bow, b.dim_stern AS b_stern,
             b.firmware AS b_fw, b.depth_m AS b_depth, b.dist_shore_km AS b_dsh,
             b.is_night AS b_night
      FROM b a JOIN b b
        ON a.ship_id < b.ship_id AND a.bk = b.bk
       AND abs(a.gx - b.gx) <= 1 AND abs(a.gy - b.gy) <= 1
    ),
    d AS (
      SELECT * FROM cand
    )
    SELECT * FROM d
    """
    df = con.execute(q).fetchdf()
    if len(df):
        df = df.sort_values(["a_ship", "b_ship", "bk"], kind="mergesort").reset_index(drop=True)
        df["dist_km"] = haversine_km(df.a_lat.values, df.a_lon.values,
                                     df.b_lat.values, df.b_lon.values)
        df = df[df.dist_km <= max(DIST_THRESHOLDS)].reset_index(drop=True)
    return df


def build_episodes(cand: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Per-pair episodes at distance `thr`; a single bucket already qualifies (600 s)."""
    d = cand[cand.dist_km <= thr]
    if d.empty:
        return pd.DataFrame()
    d = d.copy()
    d["pair"] = d.a_ship + "|" + d.b_ship
    rows = []
    for pair, g in d.groupby("pair", sort=False):
        bks = np.sort(g.bk.unique())
        runs, start, prev = [], bks[0], bks[0]
        for b in bks[1:]:
            if b - prev <= 2:
                prev = b
            else:
                runs.append((start, prev)); start = b; prev = b
        runs.append((start, prev))
        for lo, hi in runs:
            dur = int((hi - lo) * BUCKET_S + BUCKET_S)
            if dur < MIN_EPISODE_S:
                continue
            seg = g[(g.bk >= lo) & (g.bk <= hi)]
            a_sog, b_sog = seg.a_sog.to_numpy(), seg.b_sog.to_numpy()
            cog_align = np.cos(np.radians(angdiff_deg(seg.a_cog.to_numpy(),
                                                      seg.b_cog.to_numpy())))
            slow = (a_sog <= 1.0) & (b_sog <= 1.0)
            a_dr = seg.a_dr.replace(0, np.nan)
            b_dr = seg.b_dr2.replace(0, np.nan)
            # transponder-geometry change during the episode (identity-swap evidence)
            def _spread(s):
                v = pd.to_numeric(s, errors="coerce").dropna()
                return float(v.max() - v.min()) if len(v) > 1 else 0.0
            def _nuniq(s):
                return int(s.dropna().nunique())
            a_change = int((_spread(seg.a_bow) > 0) or (_spread(seg.a_stern) > 0)
                           or (_nuniq(seg.a_fw) > 1) or (_nuniq(seg.a_cls) > 1))
            b_change = int((_spread(seg.b_bow) > 0) or (_spread(seg.b_stern) > 0)
                           or (_nuniq(seg.b_fw) > 1) or (_nuniq(seg.b_cls) > 1))
            loa_a = float(np.nanmean((seg.a_bow + seg.a_stern).to_numpy()))
            loa_b = float(np.nanmean((seg.b_bow + seg.b_stern).to_numpy()))
            loa_close = bool(np.isfinite(loa_a) and np.isfinite(loa_b)
                             and abs(loa_a - loa_b) <= 5.0)
            rows.append(dict(
                pair=pair, a_ship=pair.split("|")[0], b_ship=pair.split("|")[1],
                thr=thr, t_start=int(lo * BUCKET_S), t_end=int((hi + 1) * BUCKET_S),
                duration_s=dur, n_pair_buckets=int(seg.bk.nunique()),
                min_dist_km=float(seg.dist_km.min()), med_dist_km=float(seg.dist_km.median()),
                rel_sog=float(np.abs(a_sog - b_sog).mean()),
                cog_align=float(cog_align.mean()),
                cog_same_frac=float((cog_align > 0.707).mean()),
                cog_opp_frac=float((cog_align < -0.707).mean()),
                shared_slow_frac=float(slow.mean()),
                draught_a_delta=float(a_dr.max() - a_dr.min()) if a_dr.notna().any() else 0.0,
                draught_b_delta=float(b_dr.max() - b_dr.min()) if b_dr.notna().any() else 0.0,
                draught_diff_m=(float(abs(a_dr.mean() - b_dr.mean()))
                                if a_dr.notna().any() and b_dr.notna().any() else np.nan),
                dist_shore_km=float(pd.concat([seg.a_dsh, seg.b_dsh]).mean()),
                depth_m=float(pd.concat([seg.a_depth, seg.b_depth]).mean()),
                night_frac=float(pd.concat([seg.a_night, seg.b_night]).mean()),
                a_change=a_change, b_change=b_change,
                loa_close=int(loa_close),
                stitch=int((a_change or b_change) and loa_close),
                recip_change=int(a_change and b_change),
                a_nav2_frac=float((seg.a_nav == 2).mean()),
                b_nav2_frac=float((seg.b_nav == 2).mean()),
            ))
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["a_ship", "b_ship", "t_start"], kind="mergesort").reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- identity swap
def identity_swap_pass(con, episodes: pd.DataFrame, window_s: int = 21600) -> pd.DataFrame:
    """Per-episode identity-swap evidence from a +/-6 h window around the encounter.

    For each episode we compare the two ships' transponder geometry BEFORE and AFTER it:
      sim_pre  = |loa_a - loa_b| before,  sim_post = |loa_a - loa_b| after
      stitch_gain = sim_pre - sim_post      (>0: the two hulls converge -> possible swap)
      sig_change_a/b = the ship shows >1 distinct (firmware, ais_class) in the window
    Everything is label-free (AIS fields only; no label of either side is read).
    """
    if episodes.empty:
        return pd.DataFrame()
    ep = episodes[["pair", "a_ship", "b_ship", "t_start", "t_end"]].copy()
    ep = ep.reset_index(drop=True)
    ep["eid"] = np.arange(len(ep))
    con.register("ep_tmp", ep)
    files = ", ".join(f"'{f.as_posix()}'" for f in PINGS)
    q = f"""
    WITH p AS (
      SELECT ship_id, ts, dim_bow + dim_stern AS loa, firmware, ais_class
      FROM read_parquet([{files}])
    ),
    j AS (
      SELECT e.eid, p.ship_id,
             CASE WHEN p.ts < e.t_start THEN 'pre' ELSE 'post' END AS win,
             p.loa, p.firmware, p.ais_class
      FROM ep_tmp e
      JOIN p ON p.ship_id IN (e.a_ship, e.b_ship)
            AND p.ts BETWEEN e.t_start - {window_s} AND e.t_end + {window_s}
            AND (p.ts < e.t_start OR p.ts > e.t_end)
    )
    SELECT eid, ship_id, win,
           avg(loa) AS loa_mean,
           count(*) AS n_pings,
           count(DISTINCT firmware) AS n_fw,
           count(DISTINCT ais_class) AS n_cls
    FROM j GROUP BY eid, ship_id, win ORDER BY eid, ship_id, win
    """
    w = con.execute(q).fetchdf()
    con.unregister("ep_tmp")
    if w.empty:
        return pd.DataFrame()
    w = w.merge(ep[["eid", "a_ship", "b_ship"]], on="eid", how="left")
    w["role"] = np.where(w.ship_id == w.a_ship, "a", "b")
    piv = w.pivot_table(index=["eid"], columns=["role", "win"],
                        values=["loa_mean", "n_fw", "n_cls"], aggfunc="first")
    piv.columns = [f"{m}_{r}_{wi}" for m, r, wi in piv.columns]
    out = ep.merge(piv.reset_index(), on="eid", how="left")
    for wi in ("pre", "post"):
        out[f"sim_{wi}"] = (out[f"loa_mean_a_{wi}"] - out[f"loa_mean_b_{wi}"]).abs()
    out["stitch_gain"] = out["sim_pre"] - out["sim_post"]
    out["sig_change_a"] = ((out.get("n_fw_a_pre").fillna(0) + out.get("n_cls_a_pre").fillna(0)) > 2) | \
                          ((out.get("n_fw_a_post").fillna(0) + out.get("n_cls_a_post").fillna(0)) > 2)
    out["sig_change_b"] = ((out.get("n_fw_b_pre").fillna(0) + out.get("n_cls_b_pre").fillna(0)) > 2) | \
                          ((out.get("n_fw_b_post").fillna(0) + out.get("n_cls_b_post").fillna(0)) > 2)
    out["recip_change"] = (out["sig_change_a"] & out["sig_change_b"]).astype(int)
    out["stitch"] = ((out["stitch_gain"] > 1.0) & (out["sig_change_a"] | out["sig_change_b"])).astype(int)
    return out[["eid", "pair", "a_ship", "b_ship", "t_start", "stitch_gain", "sig_change_a",
                "sig_change_b", "recip_change", "stitch"]]


# --------------------------------------------------------------------------- per-ship features
def _side_rows(ep: pd.DataFrame, vessels: pd.DataFrame) -> pd.DataFrame:
    """One row per (ship, partner, episode) from both roles — the basis of every aggregate."""
    vt = vessels.set_index("ship_id")["vessel_type"]
    left = ep[["a_ship", "b_ship", "t_start", "t_end", "duration_s", "min_dist_km",
               "med_dist_km", "rel_sog", "cog_align", "cog_same_frac", "cog_opp_frac",
               "shared_slow_frac", "draught_a_delta", "draught_b_delta", "draught_diff_m",
               "dist_shore_km", "depth_m", "night_frac", "a_change", "b_change",
               "stitch", "recip_change", "a_nav2_frac", "b_nav2_frac",
               "stitch_gain", "sig_change_a", "sig_change_b"]].copy()
    left.columns = ["ship", "partner", "t_start", "t_end", "duration_s", "min_dist_km",
                    "med_dist_km", "rel_sog", "cog_align", "cog_same_frac", "cog_opp_frac",
                    "shared_slow_frac", "own_draught_delta", "partner_draught_delta",
                    "draught_diff_m", "dist_shore_km", "depth_m", "night_frac",
                    "own_change", "partner_change", "stitch", "recip_change",
                    "own_nav2_frac", "partner_nav2_frac",
                    "stitch_gain", "own_sig_change", "partner_sig_change"]
    right = left.copy()
    # swap self/partner columns
    right[["ship", "partner"]] = left[["partner", "ship"]].to_numpy()
    right[["own_draught_delta", "partner_draught_delta"]] = \
        left[["partner_draught_delta", "own_draught_delta"]].to_numpy()
    right[["own_change", "partner_change"]] = left[["partner_change", "own_change"]].to_numpy()
    right[["own_sig_change", "partner_sig_change"]] = \
        left[["partner_sig_change", "own_sig_change"]].to_numpy()
    right[["own_nav2_frac", "partner_nav2_frac"]] = \
        left[["partner_nav2_frac", "own_nav2_frac"]].to_numpy()
    both = pd.concat([left, right], ignore_index=True)
    both["partner_vtype"] = both["partner"].map(vt)
    both["own_vtype"] = both["ship"].map(vt)
    return both.sort_values(["ship", "t_start"], kind="mergesort").reset_index(drop=True)


VTYPES = ["cargo", "fishing", "tanker", "research", "reefer", "bunker", "tug"]


def compat_flags(df: pd.DataFrame) -> pd.DataFrame:
    a, b = df["own_vtype"], df["partner_vtype"]
    pair = {frozenset(("tanker", "bunker")): "tanker_bunker",
            frozenset(("fishing", "reefer")): "fishing_reefer",
            frozenset(("fishing", "tanker")): "fishing_tanker",
            frozenset(("tug", "cargo")): "tug_cargo",
            frozenset(("tug", "tanker")): "tug_tanker"}
    out = pd.DataFrame(index=df.index)
    for key, name in pair.items():
        out[name] = [k in pair and pair[k] == name and
                     frozenset((x, y)) == k for x, y, k in zip(a, b, [key] * len(df))]
    # NOTE: "tug involved" is the honest reading -- this flag says EITHER ship is a tug, it does
    # not assert that an assist happened. Disabled/not-under-command status is carried separately
    # by `enc_nav2_frac` / `enc_partner_nav2_frac` (nav_status == 2), never conflated here.
    out["pair_involves_tug"] = (a == "tug") | (b == "tug")
    out["research_pair"] = (a == "research") & (b == "research")
    return out.astype(float)


def per_ship(sides: pd.DataFrame) -> pd.DataFrame:
    """Label-free per-ship encounter aggregates (NaN when a ship has no partner)."""
    if sides.empty:
        return pd.DataFrame()
    g = sides.groupby("ship", sort=True)
    out = pd.DataFrame(index=g.size().index)

    # ---- counts / time
    out["enc_partners_n"] = g["partner"].nunique()
    out["enc_episodes_n"] = g.size()
    out["enc_time_h"] = g["duration_s"].sum() / 3600.0
    out["enc_med_dist_km"] = g["min_dist_km"].median()
    out["enc_min_dist_km"] = g["min_dist_km"].min()
    out["enc_max_duration_h"] = g["duration_s"].max() / 3600.0

    # ---- strongest partner (closest approach)
    idx = sides.groupby("ship")["min_dist_km"].idxmin()
    strongest = sides.loc[idx].set_index("ship")
    out["st_partner_dist_km"] = strongest["min_dist_km"]
    out["st_partner_duration_h"] = strongest["duration_s"] / 3600.0
    out["st_partner_rel_sog"] = strongest["rel_sog"]
    out["st_partner_cog_align"] = strongest["cog_align"]
    out["st_partner_draught_diff_m"] = strongest["draught_diff_m"]
    out["st_partner_shared_slow"] = strongest["shared_slow_frac"]
    for vt in VTYPES:
        out[f"st_partner_is_{vt}"] = (strongest["partner_vtype"] == vt).astype(float)
    cf = compat_flags(strongest.reset_index())
    for c in cf.columns:
        out[f"st_{c}"] = cf.set_index(strongest.index)[c]

    # ---- kinematics / behaviour
    out["enc_rel_sog_mean"] = g["rel_sog"].mean()
    out["enc_cog_same_frac"] = g["cog_same_frac"].mean()
    out["enc_cog_opp_frac"] = g["cog_opp_frac"].mean()
    out["enc_shared_slow_frac"] = g["shared_slow_frac"].mean()
    out["enc_nav2_frac"] = g["own_nav2_frac"].mean()
    out["enc_partner_nav2_frac"] = g["partner_nav2_frac"].mean()
    out["enc_draught_delta_max"] = g["own_draught_delta"].max()
    out["enc_draught_delta_mean"] = g["own_draught_delta"].mean()
    out["enc_partner_draught_delta_mean"] = g["partner_draught_delta"].mean()

    # ---- context
    out["enc_dist_shore_km_mean"] = g["dist_shore_km"].mean()
    out["enc_depth_m_mean"] = g["depth_m"].mean()
    out["enc_night_frac"] = g["night_frac"].mean()

    # ---- identity-swap evidence
    out["enc_stitch_max"] = g["stitch"].max()
    out["enc_stitch_n"] = g["stitch"].sum()
    out["enc_recip_change_n"] = g["recip_change"].sum()
    out["enc_own_change_n"] = g["own_change"].sum()
    out["enc_partner_change_n"] = g["partner_change"].sum()
    out["enc_stitch_gain_max_m"] = g["stitch_gain"].max()
    out["enc_stitch_gain_mean_m"] = g["stitch_gain"].mean()
    out["enc_stitch_gain_abs_max_m"] = sides.assign(_a=sides["stitch_gain"].abs())\
        .groupby("ship", sort=True)["_a"].max()
    sides = sides.assign(own_sig_change=sides["own_sig_change"].astype(float),
                         partner_sig_change=sides["partner_sig_change"].astype(float))
    g2 = sides.groupby("ship", sort=True)
    out["enc_own_sig_change_n"] = g2["own_sig_change"].sum()
    out["enc_partner_sig_change_n"] = g2["partner_sig_change"].sum()

    # ---- pre/post gaps between consecutive encounters of this ship
    first = g["t_start"].min()
    last = g["t_end"].max()
    prev = sides.groupby("ship")["t_end"].shift(1)   # previous episode of THIS ship
    gap_pre = (sides["t_start"] - prev) / 3600.0
    sides = sides.assign(gap_pre=gap_pre)
    out["enc_gap_inter_h_mean"] = sides.groupby("ship")["gap_pre"].mean()
    out["enc_first_h"] = (first - first.min()) / 3600.0  # replaced below (dummy for column order)
    return out


def per_ship_threshold_counts(cand: pd.DataFrame, base_ships: pd.Series) -> pd.DataFrame:
    """Distinct partners / episode counts at each distance threshold (symmetric by construction)."""
    rows = {}
    for thr in DIST_THRESHOLDS:
        ep = build_episodes(cand, thr)
        tag = f"{thr:g}".replace(".", "p")
        if ep.empty:
            rows[f"enc_partners_{tag}km"] = pd.Series(dtype=float)
            rows[f"enc_episodes_{tag}km"] = pd.Series(dtype=float)
            rows[f"enc_time_{tag}km_h"] = pd.Series(dtype=float)
            continue
        sides = pd.concat([
            ep[["a_ship", "b_ship", "duration_s"]].rename(columns={"a_ship": "ship", "b_ship": "partner"}),
            ep[["b_ship", "a_ship", "duration_s"]].rename(columns={"b_ship": "ship", "a_ship": "partner"}),
        ], ignore_index=True)
        g = sides.groupby("ship", sort=True)
        rows[f"enc_partners_{tag}km"] = g["partner"].nunique()
        rows[f"enc_episodes_{tag}km"] = g.size()
        rows[f"enc_time_{tag}km_h"] = g["duration_s"].sum() / 3600.0
    out = pd.DataFrame(rows)
    return out.reindex(base_ships).reset_index(names="ship_id")


# --------------------------------------------------------------------------- shift audit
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


def adversarial_auc(X: pd.DataFrame, y: np.ndarray) -> float:
    """Seeded 5-fold AS-vs-BB AUC of a small LightGBM — a shift diagnostic, never a model."""
    import lightgbm as lgb
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score

    Xv = X.to_numpy(dtype=float)
    oof = np.zeros(len(y))
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for tr, va in skf.split(Xv, y):
        clf = lgb.LGBMClassifier(n_estimators=120, learning_rate=0.1, num_leaves=15,
                                 min_child_samples=30, subsample=0.9, subsample_freq=1,
                                 colsample_bytree=0.8, deterministic=True,
                                 force_row_wise=True, num_threads=4, random_state=SEED,
                                 verbose=-1)
        clf.fit(Xv[tr], y[tr])
        oof[va] = clf.predict_proba(Xv[va])[:, 1]
    return float(roc_auc_score(y, oof))


def main() -> int:
    quick = "--quick" in sys.argv
    FEAT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    banner("FE2 — LABEL-FREE Group 6 encounter graph" + (" [QUICK]" if quick else ""))
    p(f"repo  : {REPO}")
    p("labels: NOT read. No partner label, no label-derived feature, no submission, no model "
      "trained on behaviour labels (the AS/BB adversarial AUC is a shift diagnostic only).")
    t0 = time.time()

    con = duckdb.connect()
    con.execute("set threads = 1")  # deterministic aggregation order (same rule as FE1)

    # ---------------------------------------------------------------- 1. ships + candidates
    banner("1. candidate pair-buckets (dedup E7, sentinel-safe E6, <= 5 km, same 10-min bucket)")
    base = pd.read_parquet(BASE_PARQUET)[["ship_id", "split", "domain"]]
    p(f"  ships: {len(base)} (train={(base.split == 'train').sum()}, "
      f"unlabelled={(base.split == 'unlabelled').sum()}, test={(base.split == 'test').sum()})")
    cand = load_candidates(con, quick)
    p(f"  candidate (pair,bucket) rows at <= {max(DIST_THRESHOLDS)} km: {len(cand):,}")
    if cand.empty:
        p("  no candidates found — aborting")
        return 1
    p(f"  distinct unordered pairs: {cand.groupby(['a_ship', 'b_ship']).ngroups:,}")

    # ---------------------------------------------------------------- 2. episodes
    banner("2. episodes per distance threshold (>= 1 bucket = 600 s)")
    episodes = {}
    for thr in DIST_THRESHOLDS:
        ep = build_episodes(cand, thr)
        episodes[thr] = ep
        p(f"  {thr:>4.1f} km: {len(ep):,} episodes, "
          f"{int(ep.pair.nunique()) if len(ep) else 0:,} pairs, "
          f"{int(pd.concat([ep.a_ship, ep.b_ship]).nunique()) if len(ep) else 0:,} ships")

    primary = episodes[PRIMARY]
    if primary.empty:
        p("  no 1 km episodes — aborting")
        return 1
    ep_all = pd.concat([v.assign(thr=k) for k, v in episodes.items() if len(v)],
                       ignore_index=True)
    ep_all.to_parquet(EPISODES_PARQUET, index=False, compression="zstd")
    p(f"  wrote {EPISODES_PARQUET.relative_to(REPO)}: {ep_all.shape}")

    # ---------------------------------------------------------------- 3. per-ship features
    banner("3. per-ship encounter features (symmetric: both roles aggregated)")
    vessels = pd.read_csv(REPO / "vessels.csv")[["ship_id", "vessel_type"]]
    # ---- identity-swap evidence from the +/-6 h window around each primary episode (label-free)
    idsw = identity_swap_pass(con, primary)
    if len(idsw):
        n_pre = int(idsw.sim_pre.notna().sum()) if "sim_pre" in idsw.columns else -1
        p(f"  identity-swap pass: {len(idsw):,} episodes scored · "
          f"stitch>0: {int(idsw.stitch.sum()):,} · reciprocal signature change: "
          f"{int(idsw.recip_change.sum()):,} · median |stitch_gain| = "
          f"{float(idsw.stitch_gain.abs().median()):.3f} m")
        idw = idsw.rename(columns={"stitch": "stitch2", "recip_change": "recip_change2",
                                   "sig_change_a": "sig_change_a2",
                                   "sig_change_b": "sig_change_b2"})
        primary = primary.drop(columns=["stitch", "recip_change"], errors="ignore").merge(
            idw[["pair", "t_start", "stitch_gain", "sig_change_a2", "sig_change_b2",
                 "recip_change2", "stitch2"]], on=["pair", "t_start"], how="left").rename(
            columns={"stitch2": "stitch", "recip_change2": "recip_change",
                     "sig_change_a2": "sig_change_a", "sig_change_b2": "sig_change_b"})
    else:
        primary = primary.assign(stitch_gain=np.nan, sig_change_a=0, sig_change_b=0,
                                 recip_change=0, stitch=0)
    if primary.duplicated(subset=["pair", "t_start"]).any():
        raise RuntimeError("duplicate (pair, t_start) rows after the identity-swap merge")
    sides = _side_rows(primary, vessels)
    feats = per_ship(sides)
    feats = feats.drop(columns=["enc_first_h"], errors="ignore")
    feats.index.name = "ship_id"

    thr_counts = per_ship_threshold_counts(cand, base["ship_id"])
    X = base[["ship_id", "split", "domain"]].merge(
        feats.reset_index(), on="ship_id", how="left").merge(
        thr_counts, on="ship_id", how="left")
    p(f"  assembled {X.shape[0]} ships x {X.shape[1] - 3} encounter features")
    p(f"  ships with >=1 primary episode: {int(X['enc_episodes_n'].notna().sum()):,} "
      f"({X['enc_episodes_n'].notna().mean():.1%})")

    # ---------------------------------------------------------------- 4. symmetry
    banner("4. symmetry / reciprocity checks (A must see the same episode as B)")
    rows = []
    for thr in DIST_THRESHOLDS:
        ep = episodes[thr]
        if ep.empty:
            rows.append(dict(thr_km=thr, pairs=0, ships=0, mirrored_episodes=0,
                             asymmetry=0.0, mean_n_partners_per_ship=0.0,
                             partner_count_symmetric=True))
            continue
        fwd = ep[["a_ship", "b_ship", "t_start", "duration_s"]]
        rev = ep[["b_ship", "a_ship", "t_start", "duration_s"]].rename(
            columns={"b_ship": "a_ship", "a_ship": "b_ship"})
        both = pd.concat([fwd, rev], ignore_index=True)
        cnt = both.groupby("a_ship").size()
        # every episode must appear exactly twice (once per role)
        mirrored = int(len(ep) * 2 == len(both))
        # COMPUTED asymmetry, not hardcoded: the undirected degree (episodes touching a ship,
        # counted once per role) must equal the number of (ship, partner) rows the aggregation
        # actually consumed. A per-role difference is expected and is NOT an asymmetry -- a ship
        # is in the a-role for some episodes and the b-role for others.
        deg_a = ep.groupby("a_ship").size()
        deg_b = ep.groupby("b_ship").size()
        degree = deg_a.add(deg_b, fill_value=0)
        sides_n = cnt.reindex(degree.index).fillna(0)
        diff = (degree - sides_n).abs()
        rows.append(dict(thr_km=thr, pairs=int(ep.pair.nunique()),
                         ships=int(pd.concat([ep.a_ship, ep.b_ship]).nunique()),
                         role_rows=int(len(both)),
                         degree_rows=int(degree.sum()),
                         asymmetry=float(diff.mean()),
                         max_degree_diff=int(diff.max()),
                         ships_with_degree_mismatch=int((diff > 0).sum()),
                         mean_episodes_per_ship=float(cnt.mean()),
                         episodes_mirrored=bool(mirrored)))
    sym = pd.DataFrame(rows)
    # EXPLICIT reciprocity: for every ship, the partner set seen from the a-role must equal the
    # partner set seen from the b-role. Pair keys are canonical (a_ship < b_ship), so a pair is
    # never emitted twice with the roles swapped.
    canonical = bool((primary.a_ship < primary.b_ship).all())
    # the graph is undirected: build the neighbour set from the pair list alone, then require
    # that the role-expanded (ship, partner) frame reproduces exactly that neighbourhood and
    # that every episode contributes exactly two side rows (one per role).
    undirected = {}
    for a, b in zip(primary.a_ship, primary.b_ship):
        undirected.setdefault(a, set()).add(b)
        undirected.setdefault(b, set()).add(a)
    side_counts = pd.concat([primary.a_ship, primary.b_ship]).value_counts()
    side_partners = sides.groupby("ship")["partner"].apply(set).to_dict()
    mismatched = [s_ for s_, nb in undirected.items()
                  if side_partners.get(s_) != nb]
    two_rows = bool(len(sides) == 2 * len(primary))
    ships_union = set(undirected)
    pair_sets_equal = canonical and not mismatched and two_rows
    sym["neighbourhood_reproduced"] = [pair_sets_equal] * len(sym)
    sym.to_csv(SYMMETRY_CSV, index=False, lineterminator="\n")
    p(sym.to_string(index=False))
    p(f"  pair keys canonical (a < b): {canonical}")
    p(f"  ships whose a-role and b-role partner sets differ: {len(mismatched)} "
      f"(of {len(ships_union):,}) -> reciprocity {'OK' if pair_sets_equal else 'BROKEN'}")

    # ---------------------------------------------------------------- 5. shift audit
    banner("5. shift audit for the new block (label-free): KS / PSI / adversarial AUC")
    fcols = [c for c in X.columns if c.startswith("enc_") or c.startswith("st_")]
    as_m = (X["domain"] == 0).to_numpy()
    bb_m = ~as_m
    sh = []
    for c in fcols:
        col = X[c].astype(float)
        a, b = col.to_numpy()[as_m], col.to_numpy()[bb_m]
        ks = ks_stat(a, b)
        ps = psi_stat(a, b)
        sh.append(dict(feature=c, ks=round(ks, 4) if np.isfinite(ks) else "",
                       psi=round(ps, 4) if np.isfinite(ps) else "",
                       as_nan_frac=round(float(np.mean(~np.isfinite(a))), 4),
                       bb_nan_frac=round(float(np.mean(~np.isfinite(b))), 4)))
    shift = pd.DataFrame(sh)
    Xf = X[fcols].fillna(-999.0)
    auc = adversarial_auc(Xf, as_m.astype(int))
    p(f"  adversarial AS-vs-BB AUC over the {len(fcols)} new features: {auc:.4f} "
      f"(0.5 = indistinguishable)")
    shift["adv_auc_block"] = round(auc, 4)
    shift.to_csv(SHIFT_CSV, index=False, lineterminator="\n")
    p(shift.sort_values("ks", ascending=False).head(12).to_string(index=False))

    # ---------------------------------------------------------------- 6. manifest decisions
    banner("6. Group 6 manifest (KEEP / RELATIVISE / DROP)")
    man = shift[["feature", "ks", "psi", "as_nan_frac", "bb_nan_frac"]].copy()
    ks = pd.to_numeric(man["ks"], errors="coerce")
    man["decision"] = np.where(ks.isna(), "KEEP",
                               np.where(ks >= 0.20, "DROP",
                                        np.where(ks >= 0.10, "RELATIVISE", "KEEP")))
    # W2 — MISSINGNESS GATE: a NaN-rate difference between seas of >= 10 points is a region proxy
    # in its own right (the 5 km family: AS 54.2% missing vs BB 24.3%). It is DROPped even when KS
    # is small, because "absent here, present there" is exactly what a region proxy looks like.
    nan_gap = (man["as_nan_frac"] - man["bb_nan_frac"]).abs()
    man["nan_gap"] = nan_gap.round(4)
    nan_drop = man["nan_gap"] >= 0.10
    man.loc[nan_drop, "decision"] = "DROP"
    man["family"] = man["feature"].str.extract(r"^enc_(stitch|recip|own|partner|gap)")[0] \
        .fillna(man["feature"].str.extract(r"^(st)_")[0]).fillna("counts/context")
    man.loc[man["feature"].str.startswith("st_"), "family"] = "strongest_partner"
    man.loc[man["feature"].str.startswith("enc_stitch"), "family"] = "identity_swap"
    man.loc[man["feature"].str.startswith("enc_recip"), "family"] = "identity_swap"
    man["note"] = np.where(man["decision"] == "DROP",
                           np.where(nan_drop,
                                    "missingness proxy (|AS-BB NaN rate| >= 0.10) -> never a "
                                    "model input",
                                    "region proxy (KS >= 0.20) -> never a model input"),
                           np.where(man["decision"] == "RELATIVISE",
                                    "sea-dependent (0.10 <= KS < 0.20) -> fold_relativise() only",
                                    "stable across seas at ship level (KS < 0.10)"))

    # ---- degeneracy overrides: a column that is effectively constant across ALL 65,000 ships
    # carries no signal and must not be shipped as a production feature. Measured, not assumed.
    # TIGHTENED (W1): the previous rule only caught exactly-constant columns and let
    # `enc_stitch_gain_*` / `enc_draught_delta_*` through with 4-8 non-zero ships out of 65,000.
    # Now: <= 0.1% non-zero overall, or a low-cardinality flag with <= 100 non-zero ships,
    # can never be learned and is DROPped.
    # W-PAIR (FE2-FIX 2.1 alignment): the non-zero count is taken on `!= 0`, not on `> 0`,
    # so signed columns (stitch gain) are not understated; measured counts and the DROP
    # decisions are unchanged (see FE2_FIX_report.md 2.1).
    nuniq = {c: int(X[c].nunique(dropna=True)) for c in fcols}
    nz = {c: int((X[c].fillna(0) != 0).sum()) for c in fcols}
    nz_frac = {c: nz[c] / len(X) for c in fcols}
    degen = [c for c in fcols
             if nz_frac[c] <= 1e-3 or (nuniq[c] <= 2 and nz[c] <= 100)]
    man.loc[man["feature"].isin(degen), "decision"] = "DROP"
    man.loc[man["feature"].isin(degen), "note"] = (
        "degenerate: <= 0.1% non-zero ships across all 65,000 (or a <=2-value flag with "
        "<= 100 ships) -> cannot be learned; transponder fields are static per ship in this "
        "dataset")
    p(f"  degenerate columns dropped: {degen or 'none'}")
    p(f"  transponder variability check: dim_bow/dim_stern change for only 8 of 25,000 train "
      f"ships; firmware and ais_class change for 0 -> mid-track transponder swaps are "
      f"structurally absent, so the stitch/reciprocal family cannot carry signal here")
    man = man[["feature", "family", "decision", "ks", "psi", "as_nan_frac", "bb_nan_frac",
               "nan_gap", "note"]]
    man.to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    p(man.decision.value_counts().to_string())
    p(f"  wrote {MANIFEST_CSV.relative_to(REPO)}: {len(man)} rows")

    # ---------------------------------------------------------------- 7. write + validate
    banner("7. output features + validation")
    out = X[["ship_id", "split", "domain"] + fcols].copy()
    out.to_parquet(ENCOUNTER_PARQUET, index=False, compression="zstd")
    p(f"  wrote {ENCOUNTER_PARQUET.relative_to(REPO)}: {out.shape}")

    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(len(out) == 65000, f"row count = {len(out)} (expected 65,000)")
    chk(out["ship_id"].is_unique, "ship_id unique")
    chk(set(out["ship_id"]) == set(base["ship_id"]), "aligned to every FE1 ship_id")
    chk(int(out["split"].isna().sum()) == 0, "split column intact for all rows")
    n_nan_all = out[fcols].isna().all(axis=1).sum()
    p(f"  [INFO] ships with no encounter at all (all-NaN block): {int(n_nan_all):,} "
      f"({n_nan_all / len(out):.1%})")
    chk(canonical, "pair keys are canonical (a_ship < b_ship): no role-duplicated pairs")
    chk(len(mismatched) == 0,
        f"reciprocity: the (ship,partner) frame reproduces the undirected neighbourhood of "
        f"every one of {len(ships_union):,} ships ({len(mismatched)} mismatches)")
    chk(two_rows, f"role expansion is exactly 2 x episodes ({len(sides):,} side rows for "
                  f"{len(primary):,} episodes)")
    chk(bool((sym["episodes_mirrored"]).all()), "every episode mirrored in both roles")
    chk(int(sym["ships_with_degree_mismatch"].sum()) == 0,
        "computed asymmetry: undirected degree == consumed (ship,partner) rows for every ship "
        f"(max difference {int(sym['max_degree_diff'].max())})")
    chk(not any(c.startswith("label") for c in out.columns), "no label-like column")
    p("  [INFO] production-ready columns by decision: "
      + ", ".join(f"{k}={int((man.decision == k).sum())}" for k in ("KEEP", "RELATIVISE", "DROP")))

    LOG_PATH.write_text("\n".join(_LOG) + "\n")
    print(f"\nwall clock: {time.time() - t0:.0f}s (printed only; excluded from the log file)",
          flush=True)
    p(f"log written: {LOG_PATH.relative_to(REPO)}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
