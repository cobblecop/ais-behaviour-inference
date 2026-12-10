#!/usr/bin/env python
"""FE1 — LABEL-FREE production per-ship feature pipeline (Groups 1-5 and 7).

Groups 6 (encounter graph) and 8 (learned representations) are NOT implemented here.

*** LABEL-FREE. This script NEVER opens train_labels.csv. ***

Gates enforced
--------------
E1  as-of joins: `port_calls` only with `departure < track_start`; `licences` only where
    `valid_from <= ping_date <= valid_to` AND the ping's sector matches the licence sector;
    `registry_history` only with `date < date(track_start)` in strict UTC calendar dates.
E2  owner guard: owner-derived features are NaN + `owner_feat_available=0` for every ship in
    `work/reports/c1_owner_fold_guard.csv`.
E6  sentinels `heading=511`, `rot=-128`, `nav_status=15` are NULLed before any use.
E7  duplicates: rates/coverage use deduplicated counts; raw counts are kept as counts only.
C2  manifest gate: DROP features never enter the production matrix; RELATIVISE features are
    emitted only as raw components in the non-model-input side file and reach a model solely
    through `fold_relativise()` below.

Outputs
-------
work/features/fe1_base.parquet        production matrix (ship_id + KEEP features + owner guard)
work/features/fe1_base_raw.parquet    raw components for RELATIVISE + diagnostic DROP columns
                                      (NOT model inputs; input to the fold-aware transform)
work/features/fe1_feature_manifest.csv  feature, group, decision, source, note
work/reports/fe1_output.txt           deterministic log

Run (repo root, pinned env):
  uv run work/scripts/fe1_featurize.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import shapely

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
BASE_PARQUET = FEAT / "fe1_base.parquet"
RAW_PARQUET = FEAT / "fe1_raw_components.parquet"
MANIFEST_CSV = FEAT / "fe1_feature_manifest.csv"
LOG_PATH = OUT / "fe1_output.txt"

SEED = 20261210
R_EARTH_KM = 6371.0088
SPLITS = {
    "train": ("train_pings.parquet", "AS"),
    "unlabelled": ("unlabelled_pings.parquet", "BB"),
    "test": ("test_pings.parquet", "BB"),
}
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


# --------------------------------------------------------------------------- spatial helpers
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    a = (np.sin((lat2 - lat1) / 2) ** 2
         + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2)
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_zones():
    z = pd.read_csv(REPO / "protected_zones.csv").sort_values(["zone_id", "vertex"])
    return {zid: shapely.Polygon(g[["lon", "lat"]].to_numpy())
            for zid, g in z.groupby("zone_id")}


def sector_codes(lat: np.ndarray, lon: np.ndarray, region: str) -> np.ndarray:
    """2-degree sector grid -> integer code row*7+col (AS grid starts at 60E, BB at 80E)."""
    lon_base = 60.0 if region == "AS" else 80.0
    row = np.clip(np.floor_divide(lat - 8.0, 2.0), 0, 7).astype(np.int16)
    col = np.clip(np.floor_divide(lon - lon_base, 2.0), 0, 6).astype(np.int16)
    return (row.astype(np.int32) * 7 + col).astype(np.int16)


def in_mpa_mask(lat: np.ndarray, lon: np.ndarray, polys: dict, region: str) -> np.ndarray:
    inside = np.zeros(len(lat), dtype=bool)
    for zid, poly in polys.items():
        if not zid.startswith("Z" + region):
            continue
        minx, miny, maxx, maxy = poly.bounds
        bbox = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
        if bbox.any():
            inside[bbox] |= shapely.contains_xy(poly, lon[bbox], lat[bbox])
    return inside


def read_points(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    """Deduplicated per-ping table (E7: (ship_id, ts) duplicates are aggregated, not dropped)."""
    return con.execute(f"""
        select ship_id, ts,
               avg(lat) as lat, avg(lon) as lon, avg(sog) as sog, avg(cog) as cog,
               avg(dist_shore_km) as dist_shore_km, avg(rssi) as rssi,
               max(destination) as destination
        from read_parquet('{path.as_posix()}')
        group by ship_id, ts
        order by ship_id, ts
    """).df()


# --------------------------------------------------------------------------- ping aggregates
AGG_SQL = """
with b as (
  select ship_id, ts, lat, lon, sog, cog, heading, rot, nav_status, draught, rssi, receiver,
         wind_speed, wave_height, current_speed, current_dir, depth_m, dist_shore_km, is_night,
         dim_bow, dim_stern, firmware, ais_class, msg_type, destination
  from read_parquet('{path}')
),
m as (
  select *,
    case when heading = 511 then NULL else heading end as heading_v,
    case when rot = -128 then NULL else rot end as rot_v,
    case when nav_status = 15 then NULL else nav_status end as nav_v
  from b
),
d as (
  select *,
    ts - lag(ts) over w as dt,
    sog - lag(sog) over w as dsog,
    2 * {R} * asin(sqrt(
        pow(sin(radians(lat - lag(lat) over w) / 2), 2)
        + cos(radians(lag(lat) over w)) * cos(radians(lat))
          * pow(sin(radians(lon - lag(lon) over w) / 2), 2))) as step_km,
    ((heading_v - lag(heading_v) over w + 540) % 360) - 180 as dhead,
    ((cog - lag(cog) over w + 540) % 360) - 180 as dcog,
    depth_m - lag(depth_m) over w as ddepth
  from m window w as (partition by ship_id order by ts)
),
g as (
  select *,
    case when dt is not null and dt > 0 then step_km / (dt / 3600.0) else NULL end as step_kmh,
    dsog - lag(dsog) over w2 as jerk
  from d window w2 as (partition by ship_id order by ts)
)
select ship_id,
  -- ---- Group 1: hygiene / coverage / reporting telemetry
  count(*) as n_raw,
  count(distinct ts) as n_dedup,
  min(ts) as ts_start,
  (max(ts) - min(ts)) / 3600.0 as track_hours,
  quantile_cont(dt, 0.5) as dt_med,
  quantile_cont(dt, 0.90) as dt_p90,
  quantile_cont(dt, 0.95) as dt_p95,
  max(dt) as dt_max,
  sum(case when dt > 3600 then 1 else 0 end)::double / nullif(count(dt), 0) as gap_gt1h,
  sum(case when dt > 10800 then 1 else 0 end)::double / nullif(count(dt), 0) as gap_gt3h,
  sum(case when dt > 21600 then 1 else 0 end)::double / nullif(count(dt), 0) as gap_gt6h,
  sum(case when dt > 43200 then 1 else 0 end)::double / nullif(count(dt), 0) as gap_gt12h,
  sum(case when dt > 86400 then 1 else 0 end)::double / nullif(count(dt), 0) as gap_gt24h,
  max(case when dt > 10800 then step_km else NULL end) as gap_step_km_max,
  max(case when dt > 3600 then step_kmh else NULL end) as gap_implied_kmh,
  avg(case when receiver = 'T' then 1.0 else 0.0 end) as recv_t_share,
  avg(rssi) as rssi_mean,
  stddev_pop(rssi) as rssi_std,
  avg(case when heading = 511 then 1.0 else 0.0 end) as sentinel_heading_share,
  avg(case when rot = -128 then 1.0 else 0.0 end) as sentinel_rot_share,
  avg(case when nav_status = 15 then 1.0 else 0.0 end) as sentinel_nav_share,
  count(distinct firmware) as n_firmware,
  count(distinct ais_class) as n_ais_class,
  count(distinct msg_type) as n_msg_type,
  count(distinct dim_bow) as n_dim_bow,
  count(distinct dim_stern) as n_dim_stern,
  count(distinct draught) as n_draught,
  count(distinct destination) as n_destination,
  avg(dim_bow + dim_stern) as loa_mean,
  avg(draught) as draught_mean,
  stddev_pop(draught) as draught_std,
  -- ---- Group 2: kinematics
  sum(step_km) as gross_km,
  avg(sog) as sog_mean,
  max(sog) as sog_max,
  avg(case when sog < 0.5 then 1.0 else 0.0 end) as sog_slow_share,
  avg(step_kmh) as step_kmh_mean,
  avg(abs(step_kmh - sog)) as sog_calc_gap_abs,
  avg(abs(dsog)) as accel_abs_mean,
  avg(abs(jerk)) as jerk_abs_mean,
  avg(abs(dhead)) as turn_abs_mean,
  sum(dhead) as turn_signed_sum,
  avg(abs(dhead - dcog)) as heading_cog_slip_abs,
  avg(abs(ddepth)) as depth_step_abs,
  -- ---- Group 3: stated vs observed
  avg(case when nav_v in (1, 5) and sog > 2 then 1.0 else 0.0 end) as nav_anchor_moving_share,
  avg(case when nav_v = 0 and sog < 0.5 then 1.0 else 0.0 end) as nav_underway_still_share,
  avg(case when nav_v = 7 then 1.0 else 0.0 end) as nav_fishing_share,
  avg(case when sog between 0.5 and 3.5 and coalesce(nav_v, 0) <> 7 then 1.0 else 0.0 end)
      as slow_without_fishing_nav,
  avg(is_night) as night_share,
  avg(current_speed * cos(radians(coalesce(cog, 0) - current_dir))) as cur_along_cog,
  avg(case when is_night = 1 then sog else NULL end) as night_sog_mean,
  avg(case when is_night = 0 then sog else NULL end) as day_sog_mean,
  avg(case when is_night = 1 and sog < 0.5 then 1.0 when is_night = 1 then 0.0 else NULL end)
      as night_slow_share,
  avg(case when is_night = 0 and sog < 0.5 then 1.0 when is_night = 0 then 0.0 else NULL end)
      as day_slow_share,
  avg(case when is_night = 1 and dt > 3600 then 1.0 when is_night = 1 and dt is not null
      then 0.0 else NULL end) as night_gap_share,
  avg(case when is_night = 0 and dt > 3600 then 1.0 when is_night = 0 and dt is not null
      then 0.0 else NULL end) as day_gap_share,
  -- ---- Group 7 raw components (RELATIVISE -> fold transform only)
  avg(wind_speed) as wind_mean,
  avg(wave_height) as wave_mean,
  avg(current_speed) as current_speed_mean,
  avg(sin(radians(current_dir))) as current_dir_sin,
  avg(cos(radians(current_dir))) as current_dir_cos,
  avg(depth_m) as depth_mean,
  stddev_pop(depth_m) as depth_std,
  avg(dist_shore_km) as dist_shore_mean,
  min(dist_shore_km) as dist_shore_min,
  stddev_pop(dist_shore_km) as dist_shore_std,
  -- ---- geometry (derived distances/areas only; raw lat/lon never leave this scope)
  max(lat) - min(lat) as lat_span,
  max(lon) - min(lon) as lon_span,
  avg(lat) as lat_mean_priv,
  avg(lon) as lon_mean_priv,
  first(lat order by ts) as lat_first,
  first(lon order by ts) as lon_first,
  last(lat order by ts) as lat_last,
  last(lon order by ts) as lon_last,
  stddev_pop(case when nav_v in (1, 5) then lat else NULL end) as anchor_lat_std,
  stddev_pop(case when nav_v in (1, 5) then lon else NULL end) as anchor_lon_std,
  avg(case when sog < 1 and dist_shore_km > 50 then 1.0 else 0.0 end) as loiter_far_share,
  avg(case when current_speed > 0 then sog / (current_speed + 0.1) else NULL end) as sog_over_current
from g
group by ship_id
"""


def ping_features(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    return con.execute(AGG_SQL.format(path=path.as_posix(), R=R_EARTH_KM)).df()


# --------------------------------------------------------------------------- side tables
def licence_features(points: pd.DataFrame, lic: pd.DataFrame) -> pd.DataFrame:
    """E1: a ping is licence-covered only if valid_from <= date <= valid_to AND sector matches."""
    p = points[["ship_id", "ts"]].copy()
    p["date"] = pd.to_datetime(p["ts"], unit="s", utc=True).dt.tz_localize(None).dt.normalize()
    p["sector"] = points["sector"].to_numpy()
    # collapse to (ship, sector, date) ping counts
    grp = p.groupby(["ship_id", "sector", "date"], sort=True).size().rename("n").reset_index()
    lic = lic.copy()
    lic["valid_from"] = pd.to_datetime(lic["valid_from"])
    lic["valid_to"] = pd.to_datetime(lic["valid_to"])
    m = grp.merge(lic, on="ship_id", how="left")
    ok = (m["sector"] == m["sector_id"]) & (m["valid_from"] <= m["date"]) & (m["date"] <= m["valid_to"])
    same_sector = m["sector_id"].notna() & (m["sector"] == m["sector_id"])
    m = m.assign(covered=ok.fillna(False).to_numpy(),
                 same_sector=same_sector.to_numpy(),
                 any_lic=m["sector_id"].notna().to_numpy())
    # a (ship,sector,date) row is covered if ANY licence row matches it
    cover = (m.groupby(["ship_id", "sector", "date"], sort=True)
              .agg(n=("n", "first"), covered=("covered", "max"),
                   same_sector=("same_sector", "max"), any_lic=("any_lic", "max"))
              .reset_index())
    cover["w_same"] = cover["n"] * cover["same_sector"]
    cover["w_cov"] = cover["n"] * cover["covered"]
    cover["w_nolic"] = cover["n"] * (cover["any_lic"] & ~cover["same_sector"])
    agg = cover.groupby("ship_id", sort=True).agg(
        total=("n", "sum"), covered=("w_cov", "sum"),
        same_sector=("w_same", "sum"), other_sector=("w_nolic", "sum"))
    out = pd.DataFrame(index=agg.index)
    out["licence_cover_share"] = (agg["covered"] / agg["total"]).to_numpy()
    out["licence_other_sector_share"] = (agg["other_sector"] / agg["total"]).to_numpy()
    out["licence_expired_share"] = (
        ((agg["same_sector"] - agg["covered"]).clip(lower=0)) / agg["total"]).to_numpy()
    extra = lic.groupby("ship_id").agg(licence_n_rows=("sector_id", "size"),
                                       licence_n_sectors=("sector_id", "nunique"),
                                       licence_n_gears=("gear", "nunique"))
    out = out.join(extra, how="left")
    out["licence_n_rows"] = out["licence_n_rows"].fillna(0.0)
    out["licence_n_sectors"] = out["licence_n_sectors"].fillna(0.0)
    out["licence_n_gears"] = out["licence_n_gears"].fillna(0.0)
    return out.reset_index()


def port_call_features(df: pd.DataFrame, pc: pd.DataFrame, ports: pd.DataFrame) -> pd.DataFrame:
    """E1 as-of: only calls with departure < track_start; never overlapping the track."""
    start = pd.DataFrame({
        "ship_id": df["ship_id"],
        "track_start": pd.to_datetime(df["ts_start"], unit="s", utc=True).dt.tz_localize(None),
    })
    m = pc.merge(start, on="ship_id", how="inner")
    links = len(m)
    m = m[m["departure"] < m["track_start"]].copy()
    m["dur_days"] = (m["departure"] - m["arrival"]).dt.total_seconds() / 86400.0
    m = m.sort_values(["ship_id", "departure"], kind="mergesort")
    agg = m.groupby("ship_id").agg(
        n_port_calls_asof=("port_id", "size"),
        port_call_days_mean_asof=("dur_days", "mean"),
        last_departure=("departure", "last"),
        last_port_id=("port_id", "last"))
    out = start.merge(agg, on="ship_id", how="left")
    reg = ports.set_index("port_id")["region"]
    out["last_port_same_sea"] = np.where(
        out["last_port_id"].notna(),
        (out["last_port_id"].map(reg).to_numpy() == df.set_index("ship_id")
         .loc[out["ship_id"], "region"].to_numpy()).astype(float), np.nan)
    out["days_since_prior_port_call"] = (
        (out["track_start"] - out["last_departure"]).dt.total_seconds() / 86400.0)
    out["n_port_calls_asof"] = out["n_port_calls_asof"].fillna(0.0)
    out["port_call_days_mean_asof"] = out["port_call_days_mean_asof"].fillna(-1.0)
    p(f"    E1 port_calls: kept {len(m)}/{links} ship-call links (departure < track_start)")
    return out[["ship_id", "n_port_calls_asof", "port_call_days_mean_asof", "last_port_same_sea",
                "days_since_prior_port_call"]]


def registry_features(df: pd.DataFrame, hist: pd.DataFrame) -> pd.DataFrame:
    """E1 strict UTC: date(change) < date(track_start), calendar-date comparison."""
    start = pd.DataFrame({
        "ship_id": df["ship_id"],
        "start_date": pd.to_datetime(df["ts_start"], unit="s", utc=True)
        .dt.tz_localize(None).dt.normalize(),
    })
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    m = h.merge(start, on="ship_id", how="inner")
    n_all = len(m)
    m = m[m["date"] < m["start_date"]].copy()
    p(f"    E1 registry_history: kept {len(m)}/{n_all} changes (strict UTC date < track_start)")
    m["is_flag"] = (m["field"] == "flag").astype(float)
    m["is_name"] = (m["field"] == "name").astype(float)
    agg = m.groupby("ship_id").agg(n_flag_changes=("is_flag", "sum"),
                                   n_name_changes=("is_name", "sum"),
                                   last_change=("date", "max"))
    out = start.merge(agg, on="ship_id", how="left")
    out["n_flag_changes"] = out["n_flag_changes"].fillna(0.0)
    out["n_name_changes"] = out["n_name_changes"].fillna(0.0)
    out["days_since_reg_change"] = (
        (out["start_date"] - out["last_change"]).dt.days.astype(float)).fillna(-1.0)
    return out[["ship_id", "n_flag_changes", "n_name_changes", "days_since_reg_change"]]


def owner_features(df: pd.DataFrame, ves: pd.DataFrame, hist: pd.DataFrame,
                   guard: pd.DataFrame, start_ts: pd.Series) -> pd.DataFrame:
    """E2 owner guard: owner-derived values are NaN + availability=0 for guarded ships."""
    v = ves.copy()
    v["fleet_size"] = v.groupby("owner_id")["ship_id"].transform("size").astype(float)
    v["shell_owner"] = (v["fleet_size"] > 300).astype(float)
    h = hist.copy()
    h["date"] = pd.to_datetime(h["date"])
    reg_n = h.groupby("ship_id").size().rename("reg_changes_all")
    v = v.merge(reg_n, left_on="ship_id", right_index=True, how="left")
    v["reg_changes_all"] = v["reg_changes_all"].fillna(0.0)
    owner = v.groupby("owner_id").agg(owner_fleet_size=("fleet_size", "first"),
                                      owner_shell_flag=("shell_owner", "first"),
                                      owner_mean_reg_changes=("reg_changes_all", "mean"))
    t = v.pivot_table(index="owner_id", columns="vessel_type", values="ship_id",
                      aggfunc="count").fillna(0.0)
    tt = t.div(t.sum(axis=1), axis=0)
    ent = -(tt * np.log(tt.replace(0.0, np.nan))).sum(axis=1, skipna=True)
    owner["owner_type_entropy"] = ent
    out = df[["ship_id"]].merge(v[["ship_id", "owner_id"]], on="ship_id", how="left")
    out = out.merge(owner.reset_index(), on="owner_id", how="left")
    guarded = set(guard["ship_id"])
    mask = out["ship_id"].isin(guarded).to_numpy()
    out["owner_feat_available"] = (~mask).astype(float)
    for c in ("owner_fleet_size", "owner_shell_flag", "owner_mean_reg_changes",
              "owner_type_entropy"):
        out.loc[mask, c] = np.nan
    p(f"    E2 owner guard: masked {int(mask.sum())} of {len(out)} ships "
      f"({mask.mean():.1%}) — owner features NaN + owner_feat_available=0")
    return out[["ship_id", "owner_fleet_size", "owner_shell_flag", "owner_mean_reg_changes",
                "owner_type_entropy", "owner_feat_available"]]


# --------------------------------------------------------------------------- spatial / gap context
def spatial_features(points: pd.DataFrame, polys: dict, region: str,
                     ports: pd.DataFrame) -> pd.DataFrame:
    lat = points["lat"].to_numpy()
    lon = points["lon"].to_numpy()
    sog = points["sog"].to_numpy()
    dsh = points["dist_shore_km"].to_numpy()
    rssi = points["rssi"].to_numpy()
    ship = points["ship_id"].to_numpy()
    ts = points["ts"].to_numpy()

    sec = sector_codes(lat, lon, region)
    mpa = in_mpa_mask(lat, lon, polys, region)
    points = points.assign(sector=sec, mpa=mpa)

    # per-ping step context (deduplicated timeline)
    order = np.lexsort((ts, ship))
    s_ship, s_ts, s_sec, s_mpa = ship[order], ts[order], sec[order], mpa[order]
    dt = np.empty(len(order)); dt[:] = np.nan
    dt[1:] = np.diff(s_ts.astype(np.int64)).astype(float)
    same = np.empty(len(order), dtype=bool); same[:] = False
    same[1:] = s_ship[1:] == s_ship[:-1]
    dt[~same] = np.nan
    gap = (dt > 10800) & same
    sec_change = np.zeros(len(order), dtype=bool)
    sec_change[1:] = same[1:] & (s_sec[1:] != s_sec[:-1])
    mpa_change = np.zeros(len(order), dtype=bool)
    mpa_change[1:] = same[1:] & (s_mpa[1:] != s_mpa[:-1])
    gap_sec = pd.Series(gap & sec_change).groupby(s_ship).sum()
    gap_mpa = pd.Series(gap & mpa_change).groupby(s_ship).sum()
    gap_n = pd.Series(gap).groupby(s_ship).sum()

    df = pd.DataFrame({"ship_id": np.sort(pd.unique(ship))})
    g = pd.DataFrame({
        "ship_id": gap_n.index.to_numpy(),
        "gap_across_sector_n": gap_sec.reindex(gap_n.index).to_numpy(),
        "gap_across_mpa_n": gap_mpa.reindex(gap_n.index).to_numpy(),
        "gap_n_gt3h": gap_n.to_numpy(),
    })
    df = df.merge(g, on="ship_id", how="left")

    agg = pd.DataFrame({"ship_id": ship, "sector": sec, "mpa": mpa, "sog": sog,
                        "dsh": dsh, "rssi": rssi})
    grp = agg.groupby("ship_id", sort=True)
    df = df.merge(pd.DataFrame({
        "ship_id": grp.size().index.to_numpy(),
        "n_sectors_visited": grp["sector"].nunique().to_numpy(),
        "frac_in_mpa": grp["mpa"].mean().to_numpy(),
    }), on="ship_id", how="left")
    slow_mpa = agg.assign(v=np.where(agg["mpa"], (agg["sog"] < 3).astype(float), np.nan))
    df = df.merge(pd.DataFrame({
        "ship_id": slow_mpa.groupby("ship_id")["v"].mean().index.to_numpy(),
        "frac_slow_in_mpa": slow_mpa.groupby("ship_id")["v"].mean().to_numpy(),
    }), on="ship_id", how="left")
    # sector entropy (reporting spread)
    sc = agg.groupby(["ship_id", "sector"]).size().rename("n").reset_index()
    sc["pr"] = sc["n"] / sc.groupby("ship_id")["n"].transform("sum")
    ent = (-(sc["pr"] * np.log(sc["pr"]))).groupby(sc["ship_id"]).sum()
    df = df.merge(pd.DataFrame({"ship_id": ent.index.to_numpy(),
                                "sector_entropy": ent.to_numpy()}), on="ship_id", how="left")

    # reception density: distinct ships heard per (sector, day) in this sea
    d = pd.DatetimeIndex(pd.to_datetime(ts, unit="s", utc=True))
    d = d.tz_convert(None).normalize().to_numpy()
    cell = pd.DataFrame({"sector": sec, "day": d, "ship_id": ship})
    dens = (cell.drop_duplicates().groupby(["sector", "day"]).size().rename("n_ships").reset_index())
    cell = cell.merge(dens, on=["sector", "day"], how="left")
    df = df.merge(pd.DataFrame({
        "ship_id": cell.groupby("ship_id")["n_ships"].mean().index.to_numpy(),
        "reception_density": cell.groupby("ship_id")["n_ships"].mean().to_numpy(),
    }), on="ship_id", how="left")

    # rssi vs distance-to-shore slope proxy (per ship correlation)
    def _corr(t):
        if len(t) < 6 or t["rssi"].std() == 0 or t["dsh"].std() == 0:
            return np.nan
        return float(np.corrcoef(t["rssi"].to_numpy(), t["dsh"].to_numpy())[0, 1])

    cor = agg.groupby("ship_id").apply(_corr, include_groups=False).rename("rssi_shore_corr")
    df = df.merge(pd.DataFrame({"ship_id": cor.index.to_numpy(),
                                "rssi_shore_corr": cor.to_numpy()}), on="ship_id", how="left")

    # distances from the mean position to port classes and MPA boundary
    pos = pd.DataFrame({"ship_id": ship, "lat": lat, "lon": lon})
    mean_pos = pos.groupby("ship_id", sort=True).mean().reset_index()
    df = df.merge(mean_pos, on="ship_id", how="left")
    dmat = np.vstack([haversine_km(df["lat"].to_numpy(), df["lon"].to_numpy(), r.lat, r.lon)
                      for r in ports.itertuples()]).T
    kind = ports["kind"].to_numpy()
    df["dist_commercial_port_km"] = dmat[:, kind == "commercial"].min(axis=1)
    df["dist_fishing_port_km"] = dmat[:, kind == "fishing"].min(axis=1)
    df["dist_anchorage_km"] = dmat[:, kind == "offshore_anchorage"].min(axis=1)
    # ---- Group 3: declared destination vs observed course (destination is per-ping, never
    # backfilled, and the values are port ids -> an exact, as-of-correct mapping)
    dest_xy = ports.set_index("port_id")[["lat", "lon"]]
    dlat = points["destination"].map(dest_xy["lat"]).to_numpy(dtype=float)
    dlon = points["destination"].map(dest_xy["lon"]).to_numpy(dtype=float)
    brg = (np.degrees(np.arctan2(
        np.sin(np.radians(dlon - lon)) * np.cos(np.radians(dlat)),
        np.cos(np.radians(lat)) * np.sin(np.radians(dlat))
        - np.sin(np.radians(lat)) * np.cos(np.radians(dlat))
        * np.cos(np.radians(dlon - lon)))) + 360.0) % 360.0
    err = np.abs(((points["cog"].to_numpy() - brg + 540.0) % 360.0) - 180.0)
    known = np.isfinite(dlat)
    closing = np.where(known, np.cos(np.radians(err)) * points["sog"].to_numpy() * 1.852, np.nan)
    tmp = pd.DataFrame({"ship_id": ship, "known": known.astype(float),
                        "err": np.where(known, err, np.nan), "closing": closing})
    a = tmp.groupby("ship_id", sort=True)
    df = df.merge(pd.DataFrame({"ship_id": a.size().index.to_numpy(),
                                "dest_known_share": a["known"].mean().to_numpy(),
                                "dest_bearing_err_mean": a["err"].mean().to_numpy(),
                                "dest_closing_kmh_mean": a["closing"].mean().to_numpy()}),
                  on="ship_id", how="left")

    bdist = None
    for zid, poly in polys.items():
        if not zid.startswith("Z" + region):
            continue
        d_ = shapely.distance(shapely.boundary(poly), shapely.points(df["lon"].to_numpy(),
                                                                   df["lat"].to_numpy()))
        bdist = d_ if bdist is None else np.minimum(bdist, d_)
    km_per_deg = 111.32 * np.cos(np.radians(df["lat"].to_numpy()))
    df["dist_mpa_boundary_km"] = bdist * np.sqrt(111.32 * km_per_deg)
    return df.drop(columns=["lat", "lon"]), points


# --------------------------------------------------------------------------- decisions
C2_MATCH = {
    # FE1 column -> C2 manifest feature name (same quantity, possibly renamed)
    "ttrack": None,
}


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.unique(np.concatenate([a, b]))
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def sea_rank_auc(x: pd.Series, domain: np.ndarray) -> float:
    r = x.rank(pct=True)  # global rank is sufficient for the label-free separability check
    from sklearn.metrics import roc_auc_score
    ok = r.notna().to_numpy()
    if ok.sum() < 100 or len(np.unique(domain[ok])) < 2:
        return float("nan")
    return float(roc_auc_score(domain[ok], r.to_numpy()[ok]))


GROUP_OF = {}


def assign_group(name: str) -> int:
    return GROUP_OF.get(name, 0)


def fold_relativise(raw: pd.DataFrame, train_mask: np.ndarray, feats: list[str],
                    domain: np.ndarray) -> pd.DataFrame:
    """The ONE supported way a RELATIVISE column may reach a model.

    Fitted on training rows only (AS = the fold's training ships; BB = the label-free
    unlabelled+test pool, passed by the caller as extra mask), applied by quantile interpolation
    into [0, 1]. Mirrors the C3 harness contract exactly.
    """
    out = pd.DataFrame(index=raw.index)
    for f in feats:
        col = raw[f].astype(float)
        vals = np.full(len(raw), np.nan)
        for d in (0, 1):
            is_d = domain == d
            # AS: fitted on the fold's TRAINING ships only. BB: the label-free unlabelled+test pool.
            ref = col.to_numpy()[is_d & train_mask] if d == 0 else col.to_numpy()[is_d]
            ref = ref[np.isfinite(ref)]
            if len(ref) < 10 or np.nanmax(ref) == np.nanmin(ref):
                vals[is_d] = 0.5
                continue
            q = np.quantile(ref, np.linspace(0.0, 1.0, 101))
            q = np.maximum.accumulate(q) + np.arange(len(q)) * 1e-12
            vals[is_d] = np.interp(np.nan_to_num(col.to_numpy()[is_d], nan=q[0]), q,
                                   np.linspace(0.0, 1.0, 101))
        out[f] = vals
    return out


# FE1 column -> C2 manifest feature name, where the two name the same quantity.
C2_ALIAS = {
    "current_speed_mean": "cur_mean",
    "dist_shore_mean": "dshore_mean",
    "dist_shore_std": "dshore_std",
    "dist_shore_min": "dshore_min",
    "gap_gt1h": "gap_gt1h_share",
    "dist_commercial_port_km": "dist_nearest_commercial_km",
    "dist_anchorage_km": "dist_nearest_anchorage_km",
}

DECISION_OVERRIDE = {
    # C2 manifest DROP rows that FE1 still computes (diagnostics only, never a model input)
    "lat_mean_priv": "DROP", "lon_mean_priv": "DROP",
    # owner availability flag is not an owner aggregate: it is the E2 guard indicator itself
    "owner_feat_available": "KEEP",
}


def c2_decisions() -> dict:
    """The C2 manifest decisions, authoritative where a FE1 column names the same quantity."""
    man = pd.read_csv(REPO / "work" / "reports" / "c2_feature_manifest.csv")
    base = dict(zip(man["feature"], man["decision"]))
    out = dict(base)
    for fe1_name, c2_name in C2_ALIAS.items():
        if c2_name in base:
            out[fe1_name] = base[c2_name]
    return out

GROUP_MEMBERSHIP = {
    1: ["n_raw", "n_dedup", "dup_share", "track_hours", "dt_med", "dt_p90", "dt_p95", "dt_max",
        "gap_gt1h", "gap_gt3h", "gap_gt6h", "gap_gt12h", "gap_gt24h", "gap_step_km_max",
        "gap_implied_kmh", "gap_across_sector_n", "gap_across_mpa_n", "gap_n_gt3h",
        "recv_t_share", "rssi_mean", "rssi_std", "rssi_shore_corr", "reception_density",
        "sentinel_heading_share", "sentinel_rot_share", "sentinel_nav_share",
        "n_firmware", "n_ais_class", "n_msg_type", "n_dim_bow", "n_dim_stern", "n_draught",
        "n_destination", "loa_mean", "loa_vs_registry_m", "n_sectors_visited", "sector_entropy"],
    2: ["gross_km", "sog_mean", "sog_max", "sog_slow_share", "step_kmh_mean", "sog_calc_gap_abs",
        "accel_abs_mean", "jerk_abs_mean", "turn_abs_mean", "turn_signed_sum",
        "heading_cog_slip_abs", "depth_step_abs", "straightness", "extent_km2",
        "anchor_swing_m", "loiter_far_share"],
    3: ["nav_anchor_moving_share", "nav_underway_still_share", "nav_fishing_share",
        "slow_without_fishing_nav", "night_sog_mean", "day_sog_mean", "night_slow_share",
        "day_slow_share", "night_gap_share", "day_gap_share", "night_share",
        "dest_known_share", "dest_bearing_err_mean", "dest_closing_kmh_mean"],
    4: ["frac_in_mpa", "frac_slow_in_mpa", "dist_mpa_boundary_km", "licence_cover_share",
        "licence_expired_share", "licence_other_sector_share", "licence_n_rows",
        "licence_n_sectors", "licence_n_gears", "dist_commercial_port_km",
        "dist_fishing_port_km", "dist_anchorage_km", "n_port_calls_asof",
        "port_call_days_mean_asof", "last_port_same_sea", "days_since_prior_port_call"],
    5: ["length_m", "gross_tonnage", "year_built", "tonnage_per_m", "has_imo", "draught_mean",
        "draught_std", "draught_midtrack_change", "vessel_type_code", "flag_code",
        "n_flag_changes", "n_name_changes", "days_since_reg_change", "owner_fleet_size",
        "owner_shell_flag", "owner_mean_reg_changes", "owner_type_entropy",
        "owner_feat_available"],
    7: ["wind_mean", "wave_mean", "current_speed_mean", "current_dir_sin", "current_dir_cos",
        "sog_over_current", "cur_along_cog", "depth_mean", "depth_std", "dist_shore_mean",
        "dist_shore_min", "dist_shore_std"],
}
for _g, _names in GROUP_MEMBERSHIP.items():
    for _n in _names:
        GROUP_OF[_n] = _g

SOURCE = {
    1: "pings (DuckDB, sentinels masked, dedup-aware)",
    2: "pings (DuckDB, masked, consecutive-step window)",
    3: "pings (nav_status/cog/is_night vs observed)",
    4: "protected_zones / sectors / licences / ports / port_calls (E1 as-of)",
    5: "vessels.csv + registry_history (E1 strict UTC) + owner aggregates (E2 guard)",
    7: "pings weather/current/depth + fold_relativise() at training time",
}


# --------------------------------------------------------------------------- assembly
def build_split(con, name: str, fname: str, region: str, ctx: dict) -> pd.DataFrame:
    path = REPO / fname
    p(f"  [{name}] per-ping aggregates ...")
    ping = ping_features(con, path)
    p(f"  [{name}] deduplicated point table ...")
    pts = read_points(con, path)
    p(f"  [{name}] spatial + gap-context features ...")
    spat, pts = spatial_features(pts, ctx["polys"], region, ctx["ports"])
    p(f"  [{name}] side tables (E1) ...")
    df = ping.merge(spat, on="ship_id", how="left")
    pts_reg = pts.assign(region=region)
    df = df.merge(port_call_features(df.assign(region=region), ctx["pc"], ctx["ports"]),
                  on="ship_id", how="left")
    df = df.merge(registry_features(df, ctx["hist"]), on="ship_id", how="left")
    df = df.merge(owner_features(df, ctx["ves"], ctx["hist"], ctx["guard"], df["ts_start"]),
                  on="ship_id", how="left")
    df = df.merge(licence_features(pts_reg, ctx["lic"]), on="ship_id", how="left")
    df = df.merge(ctx["ves"][["ship_id", "vessel_type", "flag", "length_m", "gross_tonnage",
                              "year_built", "has_imo", "owner_id"]], on="ship_id", how="left")
    df["split"] = name
    df["domain"] = 0 if region == "AS" else 1
    df["region"] = region
    return df


def derive(df: pd.DataFrame) -> pd.DataFrame:
    """Derived (scale-free where possible) quantities computed from the aggregates."""
    df = df.copy()
    df["dup_share"] = 1.0 - df["n_dedup"] / df["n_raw"]
    df["loa_vs_registry_m"] = df["loa_mean"] - df["length_m"]
    df["tonnage_per_m"] = df["gross_tonnage"] / df["length_m"].replace(0.0, np.nan)
    net = haversine_km(df["lat_first"].to_numpy(), df["lon_first"].to_numpy(),
                       df["lat_last"].to_numpy(), df["lon_last"].to_numpy())
    df["straightness"] = net / df["gross_km"].replace(0.0, np.nan)
    km_per_deg = 111.32 * np.cos(np.radians(df["lat_mean_priv"].to_numpy()))
    df["extent_km2"] = (df["lat_span"].to_numpy() * 111.32) * (df["lon_span"].to_numpy() * km_per_deg)
    df["anchor_swing_m"] = np.sqrt((df["anchor_lat_std"].to_numpy() * 111320.0) ** 2
                                   + (df["anchor_lon_std"].to_numpy() * km_per_deg * 1000.0) ** 2)
    df["draught_midtrack_change"] = df["draught_std"]  # dispersion proxy, DROPped upstream
    vt = sorted(df["vessel_type"].dropna().unique().tolist())
    fl = sorted(df["flag"].dropna().unique().tolist())
    df["vessel_type_code"] = df["vessel_type"].map({k: i for i, k in enumerate(vt)}).astype(float)
    df["flag_code"] = df["flag"].map({k: i for i, k in enumerate(fl)}).astype(float)
    return df


def validate(base: pd.DataFrame, raw: pd.DataFrame, man: pd.DataFrame, guard: pd.DataFrame) -> bool:
    ok = True
    banner("4. validation checks")

    def chk(cond: bool, msg: str):
        nonlocal ok
        ok = ok and cond
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(len(base) == 65000, f"row count = {len(base)} (expected 65,000)")
    chk(base["ship_id"].is_unique, "ship_id unique across all splits")
    counts = base.groupby("split").size().to_dict()
    chk(counts == {"test": 15000, "train": 25000, "unlabelled": 25000},
        f"split sizes {counts}")

    drops = set(man.loc[man.decision == "DROP", "feature"])
    leaked = sorted(drops & set(base.columns))
    chk(not leaked, f"no DROP column in the production matrix (found: {leaked})")

    rel = set(man.loc[man.decision == "RELATIVISE", "feature"])
    leaked_rel = sorted(rel & set(base.columns))
    chk(not leaked_rel, f"no raw RELATIVISE column in the production matrix "
                        f"(found: {leaked_rel})")
    chk(rel <= set(raw.columns), f"all {len(rel)} RELATIVISE columns available as raw components")

    g = set(guard["ship_id"])
    is_g_raw = raw["ship_id"].isin(g)
    own_cols = [c for c in raw.columns if c.startswith("owner_")
                and c not in ("owner_feat_available", "owner_id")]
    masked = raw.loc[is_g_raw, own_cols].isna().all().all()
    chk(bool(masked), f"owner guard (raw components): all {len(own_cols)} owner columns are NaN "
                      f"for the {int(is_g_raw.sum())} guarded ships")
    unguarded_ok = raw.loc[~is_g_raw, own_cols].notna().all().all()
    chk(bool(unguarded_ok), "owner guard (raw components): owner values intact for unguarded ships")
    is_g = base["ship_id"].isin(g)
    chk(bool((base.loc[is_g, "owner_feat_available"] == 0).all()),
        "owner guard: owner_feat_available == 0 for every guarded ship")
    chk(bool((base.loc[~is_g, "owner_feat_available"] == 1).all()),
        "owner guard: owner_feat_available == 1 for every unguarded ship")

    num = base.select_dtypes(include=[np.number])
    n_inf = int(np.isinf(num.to_numpy()).sum())
    chk(n_inf == 0, f"no +/-inf in the production matrix ({n_inf} found)")
    nan_names = [c for c in num.columns if num[c].isna().any()]
    p(f"  [INFO] production columns containing NaN ({len(nan_names)} of {num.shape[1]}): "
      f"{', '.join(nan_names)}")

    chk(not label_reads_in_source(), "AST scan: no train_labels.csv read/open call in this script")
    return ok


DATA_FILES = ("train_pings.parquet", "unlabelled_pings.parquet", "test_pings.parquet",
              "port_calls.csv", "ports.csv", "protected_zones.csv", "sectors.csv",
              "vessels.csv", "licences.csv", "registry_history.csv",
              "work/reports/c1_owner_fold_guard.csv", "work/reports/c2_feature_manifest.csv")


def label_reads_in_source() -> list[str]:
    """AST scan: any read_csv/read_parquet/open call whose path mentions the label file."""
    import ast

    tree = ast.parse(Path(__file__).read_text())
    hits = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        name = getattr(fn, "attr", None) or getattr(fn, "id", None)
        if name not in ("read_csv", "read_parquet", "open", "read_table", "scan_csv"):
            continue
        for arg in list(node.args) + [k.value for k in node.keywords]:
            for sub in ast.walk(arg):
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                        and "train_labels" in sub.value:
                    hits.append(sub.value)
    return hits


def main() -> int:
    FEAT.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    banner("FE1 — LABEL-FREE per-ship features (Groups 1-5, 7)")
    p(f"repo  : {REPO}")
    p("labels: NOT read. No label-derived feature, prior or threshold (E10 / label-free task).")

    con = duckdb.connect()
    con.execute("set threads = 1")  # deterministic aggregation order
    ctx = {
        "polys": load_zones(),
        "ports": pd.read_csv(REPO / "ports.csv"),
        "pc": pd.read_csv(REPO / "port_calls.csv", parse_dates=["arrival", "departure"]),
        "hist": pd.read_csv(REPO / "registry_history.csv"),
        "ves": pd.read_csv(REPO / "vessels.csv"),
        "lic": pd.read_csv(REPO / "licences.csv"),
        "guard": pd.read_csv(REPO / "work" / "reports" / "c1_owner_fold_guard.csv"),
    }

    banner("1. per-split feature build")
    frames = [build_split(con, n, f, r, ctx) for n, (f, r) in SPLITS.items()]
    df = pd.concat(frames, ignore_index=True)
    df = derive(df)
    df = df.sort_values("ship_id", kind="mergesort").reset_index(drop=True)
    p(f"  assembled {len(df)} ships x {df.shape[1]} columns")

    banner("2. C2 manifest gate + label-free decisions for new features")
    all_feats = [c for c in df.columns
                 if c not in ("ship_id", "split", "domain", "region", "vessel_type", "flag",
                              "owner_id", "ts_start", "lat_first", "lon_first", "lat_last",
                              "lon_last", "lat_mean_priv", "lon_mean_priv", "lat_span",
                              "lon_span", "anchor_lat_std", "anchor_lon_std")]
    domain = df["domain"].to_numpy()
    C2_DEC = c2_decisions()
    p(f"  C2 manifest loaded: {len(C2_DEC)} decisions (DROP "
      f"{sum(v == 'DROP' for v in C2_DEC.values())}, RELATIVISE "
      f"{sum(v == 'RELATIVISE' for v in C2_DEC.values())}, KEEP "
      f"{sum(v == 'KEEP' for v in C2_DEC.values())})")
    rows = []
    for f in all_feats:
        col = df[f].astype(float)
        ks = ks_stat(col.to_numpy()[domain == 0], col.to_numpy()[domain == 1])
        rauc = sea_rank_auc(col, domain)
        if f in DECISION_OVERRIDE:
            dec = DECISION_OVERRIDE[f]
            note = "project decision applied verbatim (see FE1_report)"
        elif f in C2_DEC:
            dec = C2_DEC[f]
            note = ("C2 manifest decision applied verbatim"
                    if C2_ALIAS.get(f) is None else
                    f"C2 manifest decision applied verbatim (C2 name `{C2_ALIAS[f]}`)")
        elif np.isfinite(ks) and ks < 0.10 and (not np.isfinite(rauc) or abs(rauc - 0.5) <= 0.05):
            dec = "KEEP"
            note = "stable across seas at ship level (label-free KS/rank-AUC test)"
        else:
            dec = "RELATIVISE"
            note = "sea-dependent at ship level -> fold_relativise() only"
        rows.append(dict(feature=f, group=assign_group(f), decision=dec,
                         source=SOURCE.get(assign_group(f), "derived in fe1_featurize.py"),
                         ks_vs_sea=round(float(ks), 4) if np.isfinite(ks) else "",
                         rank_auc_vs_sea=round(float(rauc), 4) if np.isfinite(rauc) else "",
                         note=note))
    man = pd.DataFrame(rows).sort_values(["group", "feature"], kind="mergesort")
    man.to_csv(MANIFEST_CSV, index=False, lineterminator="\n")
    p(f"  decisions: KEEP={int((man.decision == 'KEEP').sum())} "
      f"RELATIVISE={int((man.decision == 'RELATIVISE').sum())} "
      f"DROP={int((man.decision == 'DROP').sum())}")

    banner("3. outputs")
    keep = man.loc[man.decision == "KEEP", "feature"].tolist()
    base_cols = ["ship_id", "split", "domain"] + keep
    base = df[base_cols].copy()
    raw_cols = ["ship_id", "split", "domain", "ts_start"] + all_feats
    raw = df[raw_cols].copy()
    base.to_parquet(BASE_PARQUET, index=False, compression="zstd")
    raw.to_parquet(RAW_PARQUET, index=False, compression="zstd")
    p(f"  {BASE_PARQUET.relative_to(REPO)}: {base.shape[0]} x {base.shape[1]} "
      f"({BASE_PARQUET.stat().st_size / 1e6:.1f} MB) — production, model-ready")
    p(f"  {RAW_PARQUET.relative_to(REPO)}: {raw.shape[0]} x {raw.shape[1]} "
      f"({RAW_PARQUET.stat().st_size / 1e6:.1f} MB) — components + diagnostics, NOT model inputs")
    p(f"  {MANIFEST_CSV.relative_to(REPO)}: {len(man)} feature rows")
    p("")
    p(man.groupby(["group", "decision"]).size().rename("n").to_string())

    validate(base, raw, man, ctx["guard"])

    banner("5. determinism")
    import hashlib
    for f in (BASE_PARQUET, RAW_PARQUET, MANIFEST_CSV):
        h = hashlib.md5(f.read_bytes()).hexdigest()
        p(f"  {h}  {f.relative_to(REPO)}")
    LOG_PATH.write_text("\n".join(_LOG) + "\n", encoding="utf-8", newline="\n")
    print(f"\nlog written: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
