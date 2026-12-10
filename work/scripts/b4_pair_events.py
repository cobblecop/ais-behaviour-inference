#!/usr/bin/env python
"""B4 - Known pairwise-event verification (LABEL-FREE detector; labels DIAGNOSTIC ONLY).

Builds a LABEL-FREE encounter detector over the TRAIN (Arabian Sea) pings using a DuckDB
grid + time-bucket self-join, reconstructs encounter episodes for ship pairs at distance
thresholds (5 / 1 / 0.5 / 0.2 km), and records per-episode geometry/kinematics.

OUTPUTS AND LABEL SAFETY (B4-FIX):
- `b4_episodes_<tag>.csv` is **LABEL-FREE** (no label-derived column). It is the only
  reusable pair source for A3/A4. Do NOT import the diagnostic file below.
- `b4_episodes_diagnostic_<tag>.csv` carries label tags (`a_label`, `b_label`, `a_pair_lab`,
  `b_pair_lab`, `pair_class`). It is **DIAGNOSTIC ONLY** and MUST NEVER be imported by A3/A4
  or used as a feature/model input/threshold/test path. It begins with a `#` comment line;
  read it with `pd.read_csv(path, comment='#')` if needed for a manual check.

LABEL RULE: `train_labels.csv` is read ONLY to tag TRAIN pairs for verification. No label
statistic is computed on unlabelled/test ships; no label-derived threshold/prior/pair-flag is
used as a feature or in any prediction/test path; no submission; no external data.

All label-based tables/thresholds are DIAGNOSTIC ONLY; production thresholds must be refit
per fold under E2, and reciprocity at inference comes only from predicted probabilities (E3).

Deduplication (E7): exact `(ship_id, ts)` duplicate pings are collapsed first, then ONE
deterministic representative is kept per `(ship_id, 10-min bucket)` BEFORE the pair join, so
each pair-bucket contributes exactly one row and episode percentiles are computed per unique
pair-bucket (no duplicate inflation of n_pair_buckets / shared_slow_s).

Usage:  uv run work/scripts/b4_pair_events.py            # full run
        uv run work/scripts/b4_pair_events.py --quick    # smaller grid, smoke test
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PINGS = ROOT / "train_pings.parquet"
VESSELS = ROOT / "vessels.csv"
LABELS = ROOT / "train_labels.csv"
OUT_DIR = ROOT / "work" / "reports"

PAIRWISE = ["fuel_transfer", "catch_transshipment", "rescue_assist", "identity_swap"]
EARTH_KM = 6371.0

# Detector parameters (label-free choices; thresholds are diagnostic, refit per fold in E2)
DIST_THRESHOLDS = [5.0, 1.0, 0.5, 0.2]     # km
PRIMARY_DIST = 1.0                          # km - primary episode threshold
BUCKET_S = 600                              # 10 min time bucket
# An episode is a maximal run of consecutive (gap <= 1 bucket) occupied buckets. A single
# bucket already qualifies: duration = (hi-lo)*BUCKET_S + BUCKET_S = 600 s = 10 min.
MIN_EPISODE_S = 600                         # >= 1 bucket (600 s = 10 min)
SLOW_SOG = 1.0                              # kn, "shared slow" definition
PAIR_SOG_FILTER = 10.0                      # kn, both sides must be <= this to be a candidate
GRID_DEG = 0.05                             # ~5.5 km cell

LABEL_COLS = ["a_label", "b_label", "a_pair_lab", "b_pair_lab", "pair_class"]


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def angdiff_deg(a, b):
    """Smallest signed circular difference a-b in degrees, result in [-180,180]."""
    return (a - b + 180.0) % 360.0 - 180.0


def load_candidates(con, quick=False):
    """Grid + time-bucket self-join over slow-ish pings; return candidate pair-rows (km<=5).

    Dedupe is applied BEFORE the join: (1) collapse exact (ship_id, ts) duplicates, then
    (2) keep one deterministic representative per (ship_id, bucket) ordered by (ts, lat, lon).
    Hence every returned row is a unique (pair, bucket) with exactly one a-ping and one b-ping.
    """
    sub = ""
    if quick:
        sub = (" AND ship_id IN (SELECT DISTINCT ship_id FROM 'train_pings.parquet' "
               "USING SAMPLE 8 PERCENT (bernoulli))")
    q = f"""
    WITH raw AS (
      SELECT ship_id, ts, lat, lon, sog, cog, heading, nav_status, draught, ais_class,
             dim_bow, dim_stern, firmware,
             CAST(floor(ts/{BUCKET_S}) AS BIGINT) AS bk,
             CAST(floor(lon/{GRID_DEG}) AS INT) AS gx,
             CAST(floor(lat/{GRID_DEG}) AS INT) AS gy
      FROM '{PINGS}'
      WHERE sog <= {PAIR_SOG_FILTER}{sub}
    ),
    d0 AS (
      SELECT *, row_number() OVER (PARTITION BY ship_id, ts ORDER BY lat, lon) AS rn_ts
      FROM raw
    ),
    p AS (
      SELECT ship_id, ts, lat, lon, sog, cog, heading, nav_status, draught, ais_class,
             dim_bow, dim_stern, firmware, bk, gx, gy
      FROM (
        SELECT *, row_number() OVER (PARTITION BY ship_id, bk ORDER BY ts, lat, lon) AS rn_bk
        FROM d0 WHERE rn_ts = 1
      ) WHERE rn_bk = 1
    ),
    cand AS (
      SELECT a.ship_id AS a_ship, b.ship_id AS b_ship, a.bk,
             a.ts AS a_ts, b.ts AS b_ts,
             a.lat AS a_lat, a.lon AS a_lon, a.sog AS a_sog, a.cog AS a_cog,
             a.heading AS a_hdg, a.nav_status AS a_nav, a.draught AS a_dr,
             a.ais_class AS a_cls, a.dim_bow AS a_bow, a.dim_stern AS a_stern,
             a.firmware AS a_fw,
             b.lat AS b_lat, b.lon AS b_lon, b.sog AS b_sog, b.cog AS b_cog,
             b.heading AS b_hdg, b.nav_status AS b_nav, b.draught AS b_dr,
             b.ais_class AS b_cls, b.dim_bow AS b_bow, b.dim_stern AS b_stern,
             b.firmware AS b_fw
      FROM p a JOIN p b
        ON a.ship_id < b.ship_id
       AND a.bk = b.bk
       AND abs(a.gx - b.gx) <= 1 AND abs(a.gy - b.gy) <= 1
    ),
    d AS (
      SELECT *,
        2*{EARTH_KM}*asin(sqrt(
          pow(sin(radians(b_lat-a_lat)/2),2) +
          cos(radians(a_lat))*cos(radians(b_lat))*pow(sin(radians(b_lon-a_lon)/2),2)
        )) AS dist_km
      FROM cand
    )
    SELECT * FROM d WHERE dist_km <= {max(DIST_THRESHOLDS)}
    """
    return con.execute(q).fetchdf()


def episode_metrics(seg: pd.DataFrame, thr: float) -> dict:
    """Per-episode aggregates over UNIQUE pair-buckets (one row per bucket after dedup)."""
    a_sog, b_sog = seg.a_sog.values, seg.b_sog.values
    rel_sog = np.abs(a_sog - b_sog)
    # COG alignment: 1 = same heading, -1 = opposite
    cog_align = np.cos(np.radians(angdiff_deg(seg.a_cog.values, seg.b_cog.values)))
    slow_buckets = int(((a_sog <= SLOW_SOG) & (b_sog <= SLOW_SOG)).sum())
    shared_slow_s = float(slow_buckets * BUCKET_S)
    # draught: within-episode change per side AND the true partner mean-draught difference
    a_dr = seg.a_dr.replace(0, np.nan)
    b_dr = seg.b_dr.replace(0, np.nan)
    a_dr_mean = float(a_dr.mean()) if a_dr.notna().any() else np.nan
    b_dr_mean = float(b_dr.mean()) if b_dr.notna().any() else np.nan
    if a_dr.notna().any() and b_dr.notna().any():
        partner_draught_diff = float(abs(a_dr_mean - b_dr_mean))
    else:
        partner_draught_diff = np.nan
    return {
        "mean_rel_sog": float(rel_sog.mean()),
        "mean_a_sog": float(a_sog.mean()),
        "mean_b_sog": float(b_sog.mean()),
        "mean_cog_align": float(cog_align.mean()),
        "frac_cog_same": float((cog_align > 0.707).mean()),     # within 45 deg
        "frac_cog_opp": float((cog_align < -0.707).mean()),     # opposite
        "shared_slow_s": shared_slow_s,
        "n_slow_buckets": slow_buckets,
        "a_draught_delta": float(a_dr.max() - a_dr.min()) if a_dr.notna().any() else np.nan,
        "b_draught_delta": float(b_dr.max() - b_dr.min()) if b_dr.notna().any() else np.nan,
        "mean_a_draught": a_dr_mean,
        "mean_b_draught": b_dr_mean,
        "partner_draught_diff_m": partner_draught_diff,
        "a_bow": float(np.nanmean(seg.a_bow.values)) if len(seg) else np.nan,
        "a_stern": float(np.nanmean(seg.a_stern.values)) if len(seg) else np.nan,
        "b_bow": float(np.nanmean(seg.b_bow.values)) if len(seg) else np.nan,
        "b_stern": float(np.nanmean(seg.b_stern.values)) if len(seg) else np.nan,
        "a_nav2_frac": float((seg.a_nav == 2).mean()),   # nav_status=2 (not under command)
        "b_nav2_frac": float((seg.b_nav == 2).mean()),
        "a_cls": seg.a_cls.mode().iloc[0] if seg.a_cls.notna().any() else "",
        "b_cls": seg.b_cls.mode().iloc[0] if seg.b_cls.notna().any() else "",
        "a_fw": seg.a_fw.mode().iloc[0] if seg.a_fw.notna().any() else "",
        "b_fw": seg.b_fw.mode().iloc[0] if seg.b_fw.notna().any() else "",
    }


def build_episodes(cand: pd.DataFrame, thr: float) -> pd.DataFrame:
    """Group candidate pair-rows (dist<=thr) into episodes of consecutive occupied buckets.

    An episode is a maximal run of buckets for one pair where every bucket has a candidate
    within `thr`, consecutive buckets are contiguous (a single missing bucket allowed).
    Duration = (hi-lo)*BUCKET_S + BUCKET_S (so a single bucket => 600 s = 10 min).
    `n_pair_buckets` = number of UNIQUE (pair, bucket) rows in the episode (duplicate-safe).
    """
    d = cand[cand.dist_km <= thr].copy()
    if d.empty:
        return pd.DataFrame()
    d["pair"] = d.a_ship + "|" + d.b_ship
    rows = []
    for pair, g in d.groupby("pair", sort=False):
        bks = np.sort(g.bk.unique())
        runs, start, prev = [], bks[0], bks[0]
        for b in bks[1:]:
            if b - prev <= 2:        # allow a single missing 10-min bucket
                prev = b
            else:
                runs.append((start, prev)); start = b; prev = b
        runs.append((start, prev))
        for lo, hi in runs:
            seg = g[(g.bk >= lo) & (g.bk <= hi)].sort_values(["bk", "a_ts", "b_ts"],
                                                                 kind="mergesort")
            dur = (hi - lo) * BUCKET_S + BUCKET_S
            if dur < MIN_EPISODE_S:
                continue
            n_pair_buckets = int(seg.bk.nunique())   # dedup-safe unique pair-buckets
            rows.append({
                "pair": pair,
                "a_ship": pair.split("|")[0],
                "b_ship": pair.split("|")[1],
                "t_start": int(lo * BUCKET_S),
                "t_end": int((hi + 1) * BUCKET_S),
                "duration_s": int(dur),
                "n_pair_buckets": n_pair_buckets,
                "min_dist_km": float(seg.dist_km.min()),
                "med_dist_km": float(seg.dist_km.median()),
                **episode_metrics(seg, thr),
            })
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["a_ship", "b_ship", "t_start"], kind="mergesort").reset_index(drop=True)
    return df


def attach_partner_type(ep: pd.DataFrame, vessels: pd.DataFrame) -> pd.DataFrame:
    vt = vessels.set_index("ship_id")["vessel_type"]
    ep["a_vtype"] = ep.a_ship.map(vt)
    ep["b_vtype"] = ep.b_ship.map(vt)
    return ep


def attach_labels(ep: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """DIAGNOSTIC ONLY: tag known pairwise class for each ship, and pair class."""
    lab = labels.set_index("ship_id")["label"]
    ep["a_label"] = ep.a_ship.map(lab)
    ep["b_label"] = ep.b_ship.map(lab)
    ep["a_pair_lab"] = ep.a_label.where(ep.a_label.isin(PAIRWISE))
    ep["b_pair_lab"] = ep.b_label.where(ep.b_label.isin(PAIRWISE))
    same = ep.a_pair_lab.notna() & (ep.a_pair_lab == ep.b_pair_lab)
    ep["pair_class"] = np.where(same, ep.a_pair_lab, "")
    return ep


def precision_recall(ep: pd.DataFrame, manifest: pd.DataFrame) -> pd.DataFrame:
    """Diagnostic P/R vs known same-class pairs (pair-level, distinct unordered pairs)."""
    out = []
    all_pairs = set(ep.pair.unique())
    n_all = len(all_pairs)
    for cls in PAIRWISE:
        sub = manifest[manifest.label == cls].sort_values("t_min").reset_index(drop=True)
        tmin = sub.t_min.values.astype("int64")
        tmax = sub.t_max.values.astype("int64")
        possible = 0
        for i in range(len(sub)):
            j = np.searchsorted(tmin, tmax[i], side="right")
            possible += max(0, j - (i + 1))
        detected = ep[(ep.a_pair_lab == cls) & (ep.b_pair_lab == cls)].pair.nunique()
        recall = detected / possible if possible else np.nan
        out.append({"class": cls, "ships": len(sub), "possible_overlap_pairs": possible,
                    "detected_known_pairs": detected,
                    "all_detected_pairs": n_all,
                    "recall_among_overlapping": round(recall, 4) if possible else np.nan,
                    "known_share_of_detected": round(detected / n_all, 6) if n_all else np.nan})
    return pd.DataFrame(out).sort_values("class").reset_index(drop=True)


def coverage_lift(ep: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Ship-level recall: fraction of each pairwise class in >=1 episode, vs all-ship
    background coverage. DIAGNOSTIC ONLY."""
    involved = set(ep.a_ship) | set(ep.b_ship)
    n_all = labels.ship_id.nunique()
    base = len(involved) / n_all
    rows = []
    for cls in PAIRWISE:
        ids = set(labels.loc[labels.label == cls, "ship_id"])
        cov = len(ids & involved) / len(ids) if ids else np.nan
        rows.append({"class": cls, "ships": len(ids), "in_>=1_episode": len(ids & involved),
                     "coverage": round(cov, 4),
                     "lift_vs_background": round(cov / base, 2) if base else np.nan})
    rows.append({"class": "(background/all ships)", "ships": n_all,
                 "in_>=1_episode": len(involved), "coverage": round(base, 4),
                 "lift_vs_background": 1.0})
    return pd.DataFrame(rows)


def percentiles(ep: pd.DataFrame, cols) -> pd.DataFrame:
    if ep.empty:
        return pd.DataFrame()
    g = ep[ep.pair_class != ""]
    frames = []
    for cls, sub in g.groupby("pair_class"):
        row = {"class": cls, "n_pairs": sub.pair.nunique()}
        for c in cols:
            if c in sub:
                s = sub[c].dropna()
                if len(s):
                    for pr in (10, 50, 90):
                        row[f"{c}_p{pr}"] = round(float(np.percentile(s, pr)), 3)
        frames.append(row)
    return pd.DataFrame(frames).sort_values("class").reset_index(drop=True)


def identity_swap_discontinuity(con, labels: pd.DataFrame) -> pd.DataFrame:
    """DIAGNOSTIC: for each known identity_swap ship, largest spatial jump within 1h and a
    cross-track stitch to the nearest other vessel vs self-continuation.

    NOTE: the cross-track stitch here uses the NEAREST other ship at post-jump time WITHOUT a
    reciprocal dim_bow/dim_stern/firmware check, so the "gain>0" rate is an UPPER BOUND.
    identity_swap is NOT a co-location event; this iterates over all known identity_swap ships.
    """
    ids = sorted(labels.loc[labels.label == "identity_swap", "ship_id"].tolist())
    if not ids:
        return pd.DataFrame()
    q = f"""
    WITH p AS (
      SELECT ship_id, ts, lat, lon,
             LAG(lat) OVER w pl_lat, LAG(lon) OVER w pl_lon, LAG(ts) OVER w pts
      FROM '{PINGS}'
      WHERE ship_id IN (SELECT unnest(?1))
      WINDOW w AS (PARTITION BY ship_id ORDER BY ts)
    ),
    j AS (
      SELECT ship_id, ts, lat, lon, pl_lat, pl_lon, pts,
        2*{EARTH_KM}*asin(sqrt(
          pow(sin(radians(lat-pl_lat)/2),2)+cos(radians(pl_lat))*cos(radians(lat))*pow(sin(radians(lon-pl_lon)/2),2)
        )) AS hop_km,
        (ts-pts)/3600.0 AS dt_h
      FROM p WHERE pl_lat IS NOT NULL AND ts>pts AND (ts-pts)/3600.0 BETWEEN 0.05 AND 1.0
    )
    SELECT ship_id, ts, lat, lon, pl_lat, pl_lon, pts, hop_km, dt_h,
           row_number() OVER (PARTITION BY ship_id ORDER BY hop_km DESC) rn
    FROM j QUALIFY rn = 1
    """
    jumps = con.execute(q, [ids]).fetchdf()
    if jumps.empty:
        return pd.DataFrame()
    rows = []
    for r in jumps.sort_values("ship_id").itertuples():
        qq = f"""
        SELECT ship_id, lat, lon, ts FROM '{PINGS}'
        WHERE ship_id <> ? AND ts BETWEEN ? AND ?
        ORDER BY ship_id
        """
        near = con.execute(qq, [r.ship_id, int(r.ts) - 1800, int(r.ts) + 1800]).fetchdf()
        if near.empty:
            rows.append(dict(a_ship=r.ship_id, jump_km=round(r.hop_km, 2), dt_h=round(r.dt_h, 3),
                             partner="", cross_stitch_km=np.nan, self_cont_km=np.nan,
                             stitch_gain=np.nan, recovered=False))
            continue
        d = haversine_km(r.lat, r.lon, near.lat.values, near.lon.values)
        k = int(np.argmin(d))          # stable: near is ordered by ship_id
        b = near.iloc[k]
        self_cont = r.hop_km
        cross = float(d[k])
        gain = self_cont - cross
        rows.append(dict(a_ship=r.ship_id, jump_km=round(r.hop_km, 2), dt_h=round(r.dt_h, 3),
                         partner=b.ship_id, cross_stitch_km=round(cross, 3),
                         self_cont_km=round(self_cont, 3), stitch_gain=round(gain, 3),
                         recovered=bool(gain > 0 and cross <= 5.0)))
    return pd.DataFrame(rows).sort_values("a_ship").reset_index(drop=True)


def build_manifest(con, labels: pd.DataFrame) -> pd.DataFrame:
    """One row per train ship: ship_id, label, t_min, t_max (DIAGNOSTIC label tag)."""
    span = con.execute(
        f"SELECT ship_id, min(ts) t_min, max(ts) t_max FROM '{PINGS}' GROUP BY 1"
    ).fetchdf()
    return span.merge(labels, on="ship_id", how="left")


def _vc(d: pd.Series, k=5) -> dict:
    """Deterministic top-k value counts: sort by (-count, value)."""
    vc = d.value_counts()
    items = sorted(vc.items(), key=lambda kv: (-kv[1], str(kv[0])))
    return dict(items[:k])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    con = duckdb.connect()
    con.execute("PRAGMA threads=6")
    vessels = pd.read_csv(VESSELS)
    labels = pd.read_csv(LABELS)  # DIAGNOSTIC ONLY

    print("=" * 78)
    print("B4 - pairwise event verification   (LABEL-FREE detector; labels DIAGNOSTIC ONLY)")
    print("=" * 78)
    print(f"params: bucket={BUCKET_S}s grid={GRID_DEG}deg pair_sog<={PAIR_SOG_FILTER}kn "
          f"thr={DIST_THRESHOLDS} min_episode={MIN_EPISODE_S}s quick={args.quick}")

    cand = load_candidates(con, quick=args.quick)
    print(f"\ncandidate pair-rows (dist<={max(DIST_THRESHOLDS)}km, deduped): {len(cand):,}  "
          f"({time.time()-t0:.1f}s)")

    all_eps = {}
    for thr in DIST_THRESHOLDS:
        eps = build_episodes(cand, thr)
        all_eps[thr] = eps
        print(f"  thr={thr:>4}km: episodes={len(eps):,}  distinct_pairs="
              f"{eps.pair.nunique() if len(eps) else 0:,}")

    ep = all_eps[PRIMARY_DIST].copy()
    ep = attach_partner_type(ep, vessels)
    ep = ep.sort_values(["a_ship", "b_ship", "t_start"], kind="mergesort").reset_index(drop=True)
    # label-free reusable source (A3/A4 may import THIS only)
    ep_labelfree = ep.drop(columns=[c for c in LABEL_COLS if c in ep.columns])
    # diagnostic copy with label tags (NEVER import in A3/A4)
    ep_diag = attach_labels(ep, labels)
    ep_diag = ep_diag.sort_values(["a_ship", "b_ship", "t_start"],
                                  kind="mergesort").reset_index(drop=True)
    manifest = build_manifest(con, labels)
    con.close()

    tag = "quick" if args.quick else "full"
    lf_out = OUT_DIR / f"b4_episodes_{tag}.csv"
    diag_out = OUT_DIR / f"b4_episodes_diagnostic_{tag}.csv"
    ep_labelfree.to_csv(lf_out, index=False)
    with open(diag_out, "w") as f:
        f.write("# DIAGNOSTIC ONLY - label-tagged episodes. A3/A4 MUST NOT import this file.\n")
        ep_diag.to_csv(f, index=False)
    print(f"\nwrote {lf_out.relative_to(ROOT)}  rows={len(ep_labelfree):,}  (LABEL-FREE)")
    print(f"wrote {diag_out.relative_to(ROOT)}  rows={len(ep_diag):,}  (DIAGNOSTIC ONLY)")

    lines = []
    def p(s=""):
        print(s); lines.append(str(s))

    p("\n" + "=" * 78)
    p(f"EPISODE COUNTS BY THRESHOLD ({tag})")
    p("=" * 78)
    for thr in DIST_THRESHOLDS:
        e = all_eps[thr]
        p(f"  thr={thr:>4}km  episodes={len(e):>6,}  pairs={e.pair.nunique() if len(e) else 0:>6,}")

    kp = ep_diag[ep_diag.pair_class != ""]
    p("\n" + "=" * 78)
    p("KNOWN PAIRWISE CLASS TAGGING (DIAGNOSTIC ONLY) - primary thr = %.1f km" % PRIMARY_DIST)
    p("=" * 78)
    p(f"episodes tagged as a known same-class pair: {len(kp):,}")
    if len(kp):
        p(kp.pair_class.value_counts().sort_index().to_string())

    pr = precision_recall(ep_diag, manifest)
    p("\n" + "=" * 78)
    p("DETECTOR PRECISION / RECALL vs KNOWN SAME-CLASS PAIRS (DIAGNOSTIC)")
    p("=" * 78)
    p(pr.to_string(index=False))

    cov = coverage_lift(ep_diag, labels)
    p("\n" + "=" * 78)
    p("SHIP-LEVEL COVERAGE (fraction of each class in >=1 episode @1km) - DIAGNOSTIC")
    p("=" * 78)
    p(cov.to_string(index=False))

    cols = ["min_dist_km", "med_dist_km", "duration_s", "mean_rel_sog", "mean_cog_align",
            "frac_cog_same", "shared_slow_s", "a_draught_delta", "b_draught_delta",
            "partner_draught_diff_m", "n_pair_buckets"]
    pc = percentiles(ep_diag, cols)
    p("\n" + "=" * 78)
    p("PER-CLASS METRIC PERCENTILES (p10/p50/p90) - DIAGNOSTIC")
    p("=" * 78)
    if len(pc):
        p(pc.to_string(index=False))
    else:
        p("(no known-class episodes at this threshold - run full)")

    p("\n" + "=" * 78)
    p("PARTNER VESSEL_TYPE PROFILE BY CLASS (DIAGNOSTIC)")
    p("=" * 78)
    for cls in PAIRWISE:
        sub = ep_diag[ep_diag.pair_class == cls]
        if len(sub) == 0:
            p(f"  {cls}: (none detected)"); continue
        p(f"  {cls}: episodes={len(sub)}")
        p("    a_vtype: " + str(_vc(sub.a_vtype)))
        p("    b_vtype: " + str(_vc(sub.b_vtype)))

    # ---- concrete label-free detection recipes (DIAGNOSTIC; refit per fold under E2) ----
    p("\n" + "=" * 78)
    p("DETECTION RECIPES (label-free; DIAGNOSTIC - refit thresholds per fold under E2)")
    p("=" * 78)
    def _q(df, col, qd, default):
        s = df[col].dropna() if col in df else pd.Series(dtype=float)
        return float(np.percentile(s, qd)) if len(s) else default
    for cls in ["fuel_transfer", "catch_transshipment", "rescue_assist"]:
        sub = ep_diag[ep_diag.pair_class == cls]
        if len(sub) == 0:
            p(f"  {cls}: insufficient detections"); continue
        p(f"  {cls}  (n_episodes={len(sub)}, n_pairs={sub.pair.nunique()})")
        p(f"    min_dist <= {_q(sub,'min_dist_km',90,1.0):.3f} km ; "
          f"duration >= {_q(sub,'duration_s',10,600):.0f} s ; "
          f"med_dist <= {_q(sub,'med_dist_km',90,1.0):.3f} km")
        p(f"    slow-shared >= {_q(sub,'shared_slow_s',10,600):.0f} s ; "
          f"rel_sog <= {_q(sub,'mean_rel_sog',90,1.0):.2f} kn")
    p("  identity_swap: spatial hop within 1h exceeding ~5x the ship's median hop, with a "
      "cross-track stitch to a nearby vessel that beats self-continuation (gain>0) — an "
      "UPPER BOUND without the reciprocal dim/firmware check.")

    con2 = duckdb.connect(); con2.execute("PRAGMA threads=6")
    sd = identity_swap_discontinuity(con2, labels)
    con2.close()
    p("\n" + "=" * 78)
    p("IDENTITY_SWAP TRACK-DISCONTINUITY + CROSS-TRACK STITCH (DIAGNOSTIC)")
    p("=" * 78)
    if len(sd):
        sd.to_csv(OUT_DIR / f"b4_identity_stitch_{tag}.csv", index=False)
        (OUT_DIR / f"b4_identity_stitch_{tag}.txt").write_text(sd.to_string(index=False))
        p(sd.head(20).to_string(index=False))
        p(f"\nidentity_swap ships examined: {len(sd)}")
        p(f"  largest jump p50/p90/p99 km: "
          f"{sd.jump_km.median():.1f}/{sd.jump_km.quantile(.9):.1f}/{sd.jump_km.quantile(.99):.1f}")
        p(f"  cross-track stitch gain>0 (UPPER BOUND, no reciprocal dim/firmware check): "
          f"{(sd.stitch_gain > 0).mean():.1%}")
        p(f"  recovered (gain>0 and cross<=5km): {sd.recovered.mean():.1%}")
        con3 = duckdb.connect()
        bq = f"""
        WITH p AS (
          SELECT ship_id, ts, lat, lon,
                 LAG(lat) OVER w pl_lat, LAG(lon) OVER w pl_lon, LAG(ts) OVER w pts
          FROM '{PINGS}' WINDOW w AS (PARTITION BY ship_id ORDER BY ts)),
        j AS (SELECT ship_id, 2*{EARTH_KM}*asin(sqrt(
            pow(sin(radians(lat-pl_lat)/2),2)+cos(radians(pl_lat))*cos(radians(lat))*pow(sin(radians(lon-pl_lon)/2),2)
          )) hop, (ts-pts)/3600.0 dh FROM p WHERE pl_lat IS NOT NULL AND ts>pts AND (ts-pts)/3600.0 BETWEEN 0.05 AND 1.0)
        SELECT quantile_cont(mh,0.5) med, quantile_cont(mh,0.99) p99
        FROM (SELECT ship_id, max(hop) AS mh FROM j GROUP BY 1)
        """
        r2 = con3.execute(bq).fetchone(); con3.close()
        p(f"  BACKGROUND (all ships) per-ship max-hop p50/p99 km: {r2[0]:.1f}/{r2[1]:.1f}")
    else:
        p("(no known identity_swap ships)")

    p("\nNOTE: label use is DIAGNOSTIC ONLY. No label-derived threshold/prior/pair flag is a "
      "feature. Production thresholds must be refit per fold (E2); reciprocity at inference "
      "comes only from predicted probabilities (E3).")
    p("\nCAVEAT: PAIR_SOG_FILTER=%.0f kn may exclude fast rescue/tow geometries and is a "
      "plausible cause of low rescue_recall." % PAIR_SOG_FILTER)
    out_txt = OUT_DIR / f"b4_output_{tag}.txt"
    out_txt.write_text("\n".join(lines))
    print(f"\nwrote {out_txt.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
