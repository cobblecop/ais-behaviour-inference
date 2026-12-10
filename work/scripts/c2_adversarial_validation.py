#!/usr/bin/env python
"""C2 — LABEL-FREE adversarial validation and feature-pruning manifest.

*** LABEL-FREE. This script NEVER opens train_labels.csv or reads sample_submission labels. ***

It builds a CANDIDATE per-ship feature matrix over all 65,000 ships (train AS, unlabelled BB,
test BB), covering raw/leaky, sea-relative and static candidates, then fits a seeded,
deterministic LightGBM domain discriminator (AS=0 / BB=1) with

  * StratifiedKFold(5, shuffle=True, random_state=20261210)   -> primary AUC
  * GroupKFold(5) by owner_id                                 -> owner-identity sensitivity

and re-runs the discriminator on the PRUNED and on the PRUNED+RELATIVISED feature sets to
measure the residual AS/BB separability. Outputs (deterministic, byte-identical across runs):

  work/reports/c2_feature_manifest.csv     one row per candidate feature + decision
  work/reports/c2_adversarial_output.txt   full raw log (AUC ladders, importances, KS table)
  work/reports/c2_candidate_matrix.parquet the 65,000 x N label-free candidate matrix (cached)

E1 as-of joins (port_calls filtered to departure < track_start), E6 sentinel masking and E7
duplicate aggregation are applied. The discriminator is DIAGNOSTIC ONLY: it is never a
production feature and never produces a prediction.

Run (repo root, pinned env):
  uv run work/scripts/c2_adversarial_validation.py
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import shapely
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold, StratifiedKFold

REPO = Path(__file__).resolve().parents[2]
OUT_REPORTS = REPO / "work" / "reports"
MANIFEST_PATH = OUT_REPORTS / "c2_feature_manifest.csv"
LOG_PATH = OUT_REPORTS / "c2_adversarial_output.txt"
MATRIX_PATH = OUT_REPORTS / "c2_candidate_matrix.parquet"

SEED = 20261210  # project seed, binding (never 42 / 0)
N_SPLITS = 5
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


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- geometry helpers
def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, (lat1, lon1, lat2, lon2))
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2.0) ** 2
    return 2.0 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def load_zones():
    z = pd.read_csv(REPO / "protected_zones.csv")
    polys = {}
    for zid, g in z.sort_values(["zone_id", "vertex"]).groupby("zone_id"):
        polys[zid] = shapely.Polygon(g[["lon", "lat"]].to_numpy())
    return polys


def load_ports():
    return pd.read_csv(REPO / "ports.csv")


def mpa_features(frame: pd.DataFrame, polys: dict, region: str) -> pd.DataFrame:
    """Per-ship MPA containment (E7-safe fraction), raw zone id and boundary distance.

    Uses every ping (deduplication is irrelevant for a *fraction* of positions, and the
    per-ship fraction is unaffected by repeated identical timestamps at the same position).
    """
    lat = frame["lat"].to_numpy(dtype=float)
    lon = frame["lon"].to_numpy(dtype=float)
    codes = frame["ship_code"].to_numpy()
    n_ships = int(codes.max()) + 1

    zone_ids = sorted(z for z in polys if z.startswith("Z" + region))
    inside = np.zeros(len(frame), dtype=bool)
    zone_of = np.full(len(frame), -1, dtype=np.int16)
    zone_index = {z: i + 1 for i, z in enumerate(zone_ids)}
    for zid in zone_ids:
        poly = polys[zid]
        minx, miny, maxx, maxy = poly.bounds
        bbox = (lon >= minx) & (lon <= maxx) & (lat >= miny) & (lat <= maxy)
        if not bbox.any():
            continue
        hit = np.zeros(len(frame), dtype=bool)
        hit[bbox] = shapely.contains_xy(poly, lon[bbox], lat[bbox])
        zone_of[hit & ~inside] = zone_index[zid]
        inside |= hit

    frac_in_mpa = np.bincount(codes, weights=inside.astype(float), minlength=n_ships) / np.bincount(
        codes, minlength=n_ships
    )
    # dominant raw zone id (mode of the zones a ship was seen inside; -1 = never inside)
    dom_zone = np.full(n_ships, -1, dtype=np.int16)
    if inside.any():
        zc = pd.DataFrame({"ship": codes[inside], "zone": zone_of[inside]})
        mode = zc.groupby(["ship", "zone"]).size().reset_index(name="n")
        mode = mode.sort_values(["ship", "n", "zone"], ascending=[True, False, True])
        best = mode.drop_duplicates("ship", keep="first")
        dom_zone[best["ship"].to_numpy()] = best["zone"].to_numpy()
    return pd.DataFrame({"ship_code": np.arange(n_ships), "frac_in_mpa": frac_in_mpa,
                         "mpa_zone_id": dom_zone})


def sector_features(frame: pd.DataFrame, region: str) -> np.ndarray:
    """Dominant raw sector id per ship (2-degree boxes; arithmetic grid, no geometry lib)."""
    lat = frame["lat"].to_numpy(dtype=float)
    lon = frame["lon"].to_numpy(dtype=float)
    codes = frame["ship_code"].to_numpy()
    n_ships = int(codes.max()) + 1
    lat_base = 8.0
    lon_base = 60.0 if region == "AS" else 80.0
    row = np.floor_divide(lat - lat_base, 2.0).astype(np.int16)
    col = np.floor_divide(lon - lon_base, 2.0).astype(np.int16)
    row = np.clip(row, 0, 7)
    col = np.clip(col, 0, 6)
    sector = (row.astype(np.int32) * 7 + col).astype(np.int16)
    # mode per ship, tie-broken by smallest sector code (deterministic)
    order = np.lexsort((sector, codes))
    s_sorted = sector[order]
    c_sorted = codes[order]
    best = np.full(n_ships, -1, dtype=np.int16)
    if len(s_sorted):
        # run-length encode
        new_grp = np.empty(len(s_sorted), dtype=bool)
        new_grp[0] = True
        new_grp[1:] = (s_sorted[1:] != s_sorted[:-1]) | (c_sorted[1:] != c_sorted[:-1])
        starts = np.flatnonzero(new_grp)
        ends = np.append(starts[1:], len(s_sorted))
        counts = ends - starts
        df = pd.DataFrame({"ship": c_sorted[starts], "sector": s_sorted[starts], "n": counts})
        df = df.sort_values(["ship", "n", "sector"], ascending=[True, False, True])
        best_df = df.drop_duplicates("ship", keep="first")
        best[best_df["ship"].to_numpy()] = best_df["sector"].to_numpy()
    return best

# --------------------------------------------------------------------------- ping aggregates
def per_ship_ping_stats(con: duckdb.DuckDBPyConnection, path: Path) -> pd.DataFrame:
    """Per-ship ping summaries. E6 sentinels masked, E7 duplicate-aware counts."""
    base = f"""
    with base as (
      select ship_id, ts, sog, cog, lat, lon, heading, nav_status,
             case when heading = 511 then NULL else heading end as heading_v,
             case when rot = -128 then NULL else rot end as rot_v,
             case when nav_status = 15 then NULL else nav_status end as nav_v,
             wind_speed, wave_height, current_speed, current_dir, depth_m,
             dist_shore_km, is_night, draught, dim_bow, dim_stern
      from read_parquet('{path.as_posix()}')
    )
    select ship_id,
      count(*) as n_raw,
      count(distinct ts) as n_dedup,
      min(ts) as ts_start,
      (max(ts) - min(ts)) / 3600.0 as track_hours,
      avg(lat) as lat_mean, avg(lon) as lon_mean,
      avg(sog) as sog_mean, stddev_pop(sog) as sog_std, max(sog) as sog_max,
      sum(case when sog < 0.5 then 1 else 0 end)::double / count(*) as sog_slow_share,
      avg(wind_speed) as wind_mean, avg(wave_height) as wave_mean,
      avg(current_speed) as cur_mean,
      avg(current_speed * cos(radians(coalesce(cog, 0) - current_dir))) as cur_along_cog,
      avg(depth_m) as depth_mean, stddev_pop(depth_m) as depth_std,
      avg(dist_shore_km) as dshore_mean, min(dist_shore_km) as dshore_min,
      stddev_pop(dist_shore_km) as dshore_std,
      avg(is_night) as night_share,
      avg(draught) as draught_mean, stddev_pop(draught) as draught_std,
      avg(dim_bow + dim_stern) as loa_mean,
      avg(case when heading = 511 then 1.0 else 0.0 end) as heading511_share,
      avg(case when nav_status = 15 then 1.0 else 0.0 end) as nav15_share
    from base group by ship_id
    """
    lagged = f"""
    with d as (
      select ship_id, ts, depth_m,
             depth_m - lag(depth_m) over (partition by ship_id order by ts) as ddepth,
             ts - lag(ts) over (partition by ship_id order by ts) as dt
      from read_parquet('{path.as_posix()}')
    )
    select ship_id,
      median(dt) as dt_med,
      quantile_cont(dt, 0.9) as dt_p90,
      sum(case when dt > 3600 then 1 else 0 end)::double / count(*) as gap_gt1h,
      avg(abs(ddepth)) as depth_grad
    from d where dt is not null and dt >= 0 group by ship_id
    """
    a = con.execute(base).df()
    b = con.execute(lagged).df()
    return a.merge(b, on="ship_id", how="left")


def add_spatial(df: pd.DataFrame, con, path: Path, region: str, polys, ports) -> pd.DataFrame:
    """MPA / sector / port-distance candidates (needs per-ping positions)."""
    cols = con.execute(
        f"select ship_id, lat, lon from read_parquet('{path.as_posix()}')"
    ).df()
    cols["ship_code"] = pd.Categorical(cols["ship_id"], categories=df["ship_id"]).codes
    if (cols["ship_code"] < 0).any():  # pragma: no cover - defensive
        raise RuntimeError("ship_code alignment failed")
    mpa = mpa_features(cols, polys, region)
    sec = sector_features(cols, region)
    mpa["sector_code"] = sec

    lat = df["lat_mean"].to_numpy(dtype=float)
    lon = df["lon_mean"].to_numpy(dtype=float)

    # raw nearest port id + physical distances (nearest of all ports / anchorages)
    dists = np.vstack([haversine_km(lat, lon, r.lat, r.lon) for r in ports.itertuples()]).T
    nearest_idx = np.argmin(dists, axis=1)
    df = df.copy()
    df["nearest_port_id"] = nearest_idx + 1  # 1-based code over the global ports.csv order
    df["dist_nearest_port_km"] = dists.min(axis=1)
    anchor_mask = (ports["kind"] == "offshore_anchorage").to_numpy()
    df["dist_nearest_anchorage_km"] = dists[:, anchor_mask].min(axis=1)
    # distances to sea-local commercial / fishing ports (physically comparable quantity)
    df["dist_nearest_commercial_km"] = dists[:, (ports["kind"] == "commercial").to_numpy()].min(axis=1)

    # distance to nearest MPA boundary (mean position, degrees -> km approximation)
    zone_ids = sorted(z for z in polys if z.startswith("Z" + region))
    bdist = None
    for zid in zone_ids:
        b = shapely.boundary(polys[zid])
        d = shapely.distance(b, shapely.points(lon, lat))
        bdist = d if bdist is None else np.minimum(bdist, d)
    km_per_deg = 111.32 * np.cos(np.radians(lat))
    df["dist_mpa_boundary_km"] = bdist * np.sqrt(111.32 * km_per_deg)

    df = df.merge(mpa, left_index=True, right_on="ship_code", how="left").drop(
        columns=["ship_code"]
    )
    df = df.reset_index(drop=True)
    return df


# --------------------------------------------------------------------------- side tables
def add_port_calls(df: pd.DataFrame, pc: pd.DataFrame, port_order: dict,
                   label: str = "") -> pd.DataFrame:
    """E1 as-of port_calls: only calls whose departure is strictly before track start."""
    # port_calls timestamps are UTC; compare as tz-naive UTC (E1: departure < track_start)
    ts_start = pd.to_datetime(df["ts_start"], unit="s", utc=True).dt.tz_localize(None)
    start = pd.DataFrame({"ship_id": df["ship_id"], "track_start": ts_start})
    m = pc.merge(start, on="ship_id", how="inner")
    pc_links = m
    m = m[m["departure"] < m["track_start"]].copy()
    m = m.sort_values(["ship_id", "departure"], kind="mergesort")
    agg = m.groupby("ship_id").agg(
        n_port_calls_asof=("port_id", "size"),
        last_port_id_raw=("port_id", "last"),
        last_departure=("departure", "last"),
    )
    out = start.merge(agg, on="ship_id", how="left")
    out["n_port_calls_asof"] = out["n_port_calls_asof"].fillna(0).astype(float)
    out["last_port_id_asof"] = out["last_port_id_raw"].map(port_order).fillna(-1).astype(float)
    out["days_since_prior_port_call"] = (
        (out["track_start"] - out["last_departure"]).dt.total_seconds() / 86400.0
    ).fillna(-1.0)
    p(f"  [{label}] E1 port_calls: {len(m)}/{len(pc_links)} ship-call links kept "
      f"(departure < track_start); ships with >=1 prior call: "
      f"{int((out['n_port_calls_asof'] > 0).sum())}/{len(out)}")
    return df.merge(
        out[["ship_id", "n_port_calls_asof", "last_port_id_asof", "days_since_prior_port_call"]],
        on="ship_id",
        how="left",
    )


def add_static(df: pd.DataFrame) -> pd.DataFrame:
    """Registry statics + global category codes (arbitrary codes: categorical use only)."""
    v = pd.read_csv(REPO / "vessels.csv")
    vtype = sorted(v["vessel_type"].dropna().unique().tolist())
    flag = sorted(v["flag"].dropna().unique().tolist())
    v = v.assign(
        vessel_type_code=v["vessel_type"].map({k: i for i, k in enumerate(vtype)}),
        flag_code=v["flag"].map({k: i for i, k in enumerate(flag)}),
    )
    fleet = v.groupby("owner_id")["ship_id"].transform("size")
    v = v.assign(owner_fleet_size=fleet.astype(float))
    cols = ["ship_id", "owner_id", "vessel_type_code", "flag_code", "length_m",
            "gross_tonnage", "year_built", "has_imo", "owner_fleet_size"]
    return df.merge(v[cols], on="ship_id", how="left")


def add_calendar(df: pd.DataFrame) -> pd.DataFrame:
    start = pd.to_datetime(df["ts_start"], unit="s", utc=True)
    df = df.copy()
    df["track_month"] = start.dt.month.astype(float)
    df["track_day"] = start.dt.day.astype(float)
    df["track_start_utc"] = start.dt.strftime("%Y-%m-%dT%H:%M:%SZ")
    return df


# --------------------------------------------------------------------------- candidate matrix
FEATURES = [
    # (name, family)
    ("lat_mean", "raw"),
    ("lon_mean", "raw"),
    ("nearest_port_id", "raw"),
    ("sector_code", "raw"),
    ("mpa_zone_id", "raw"),
    ("wind_mean", "raw"),
    ("wave_mean", "raw"),
    ("cur_mean", "raw"),
    ("track_month", "raw"),
    ("track_day", "raw"),
    ("last_port_id_asof", "raw"),
    ("dist_nearest_port_km", "relativised"),
    ("dist_nearest_anchorage_km", "relativised"),
    ("dist_nearest_commercial_km", "relativised"),
    ("dist_mpa_boundary_km", "relativised"),
    ("frac_in_mpa", "relativised"),
    ("depth_mean", "relativised"),
    ("depth_std", "relativised"),
    ("depth_grad", "relativised"),
    ("wind_anomaly_z", "relativised"),
    ("wave_anomaly_z", "relativised"),
    ("cur_anomaly_z", "relativised"),
    ("cur_along_cog", "relativised"),
    ("dshore_mean", "relativised"),
    ("dshore_min", "relativised"),
    ("dshore_std", "relativised"),
    ("night_share", "relativised"),
    ("track_hours", "relativised"),
    ("ping_rate_per_h", "relativised"),
    ("n_dedup", "relativised"),
    ("n_raw", "relativised"),
    ("dup_share", "relativised"),
    ("gap_gt1h_share", "relativised"),
    ("dt_med", "relativised"),
    ("dt_p90", "relativised"),
    ("sog_mean", "relativised"),
    ("sog_std", "relativised"),
    ("sog_max", "relativised"),
    ("sog_slow_share", "relativised"),
    ("n_port_calls_asof", "relativised"),
    ("days_since_prior_port_call", "relativised"),
    ("length_m", "static"),
    ("gross_tonnage", "static"),
    ("year_built", "static"),
    ("has_imo", "static"),
    ("draught_mean", "static"),
    ("draught_std", "static"),
    ("loa_mean", "static"),
    ("vessel_type_code", "static"),
    ("flag_code", "static"),
    ("owner_fleet_size", "static"),
]

CATEGORICAL = ["nearest_port_id", "sector_code", "mpa_zone_id", "last_port_id_asof",
               "vessel_type_code", "flag_code"]


def build_matrix() -> pd.DataFrame:
    polys = load_zones()
    ports = load_ports()
    port_order = {pid: i + 1 for i, pid in enumerate(ports["port_id"])}
    pc = pd.read_csv(REPO / "port_calls.csv", parse_dates=["arrival", "departure"])
    con = duckdb.connect()
    con.execute("set threads = 1")

    frames = []
    for name, (fname, region) in SPLITS.items():
        path = REPO / fname
        p(f"  [{name}] aggregating pings ...")
        df = per_ship_ping_stats(con, path)
        df = add_spatial(df, con, path, region, polys, ports)
        df = add_port_calls(df, pc, port_order, label=name)
        df = add_static(df)
        df = add_calendar(df)
        df["domain"] = 0 if region == "AS" else 1
        df["split"] = name
        frames.append(df)
        p(f"  [{name}] ships={len(df)} pings={int(df['n_raw'].sum())}")

    m = pd.concat(frames, ignore_index=True)

    # derived candidates (label-free)
    m["ping_rate_per_h"] = m["n_dedup"] / m["track_hours"].replace(0.0, np.nan)
    m["dup_share"] = 1.0 - m["n_dedup"] / m["n_raw"]
    m["gap_gt1h_share"] = m["gap_gt1h"]
    m["dt_p90"] = m["dt_p90"]

    # sea-relative weather anomalies: per-sea z-score of the per-ship environmental mean.
    # Label-free (no behaviour label involved); in production these statistics must be fit
    # per fold on AS (E2/W3) and from unlabelled+test for BB, exactly as the plan requires.
    for src, dst in (("wind_mean", "wind_anomaly_z"), ("wave_mean", "wave_anomaly_z"),
                     ("cur_mean", "cur_anomaly_z")):
        g = m.groupby("domain")[src]
        m[dst] = (m[src] - g.transform("mean")) / g.transform("std").replace(0.0, np.nan)

    m = m.sort_values("ship_id", kind="mergesort").reset_index(drop=True)
    return m


# --------------------------------------------------------------------------- adversarial model
LGBM_PARAMS = dict(
    objective="binary",
    metric="auc",
    learning_rate=0.05,
    num_leaves=31,
    min_child_samples=20,
    feature_fraction=0.9,
    n_estimators=400,
    deterministic=True,
    force_row_wise=True,
    num_threads=4,
    n_jobs=4,
    random_state=SEED,
    bagging_seed=SEED,
    feature_fraction_seed=SEED,
    data_random_seed=SEED,
    verbose=-1,
)


def make_model():
    import lightgbm as lgb

    return lgb.LGBMClassifier(**LGBM_PARAMS)


def cv_auc(X: pd.DataFrame, y: np.ndarray, groups, cats: list[str]):
    """5-fold AUCs + mean gain importance. Seeded and fully deterministic."""
    if groups is None:
        folds = StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                random_state=SEED).split(X, y)
    else:
        folds = GroupKFold(n_splits=N_SPLITS).split(X, y, groups)
    aucs, gains = [], []
    for tr, va in folds:
        model = make_model()
        model.fit(X.iloc[tr], y[tr], categorical_feature=cats)
        aucs.append(float(roc_auc_score(y[va], model.predict_proba(X.iloc[va])[:, 1])))
        gains.append(model.booster_.feature_importance(importance_type="gain"))
    imp = pd.Series(np.mean(np.vstack(gains), axis=0), index=X.columns)
    return np.array(aucs), imp


def permutation_importance_run(X, y, cats, n_repeats=3):
    """Permutation importance on a genuine HELD-OUT fold (fold 0 of the seeded split)."""
    from sklearn.inspection import permutation_importance

    tr, va = next(iter(StratifiedKFold(n_splits=N_SPLITS, shuffle=True,
                                       random_state=SEED).split(X, y)))
    model = make_model()
    model.fit(X.iloc[tr], y[tr], categorical_feature=cats)
    rng = np.random.default_rng(SEED)
    idx = np.sort(rng.choice(len(va), size=min(4000, len(va)), replace=False))
    r = permutation_importance(
        model, X.iloc[np.asarray(va)[idx]],
        np.asarray(y)[np.asarray(va)[idx]],
        scoring="roc_auc", n_repeats=n_repeats, random_state=SEED, n_jobs=1,
    )
    return pd.Series(r.importances_mean, index=X.columns), r.importances_std


def ks_stat(a: np.ndarray, b: np.ndarray) -> float:
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]
    if len(a) == 0 or len(b) == 0:
        return float("nan")
    grid = np.sort(np.unique(np.concatenate([a, b])))
    ca = np.searchsorted(np.sort(a), grid, side="right") / len(a)
    cb = np.searchsorted(np.sort(b), grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


MANDATED_DROP = {
    "lat_mean", "lon_mean", "nearest_port_id", "sector_code", "mpa_zone_id",
    "wind_mean", "wave_mean", "cur_mean", "track_month", "track_day", "last_port_id_asof",
}

# Additional point-mass-contaminated candidates that are unusable as model inputs.
SPECIAL_DROP = {
    "draught_std": (
        "99% exact zeros in both seas (a reporting artefact, not a measurement); the nonzero "
        "share is 0.8% AS vs 1.3% BB, so the value is a near-perfect sea fingerprint"
    ),
    "sog_slow_share": (
        "heavy point mass: per-sea rank still separates (residual AUC 0.79); use the "
        "deduplicated slow-time fraction from the behaviour pipeline instead"
    ),
    "has_imo": (
        "BINARY point mass: 72.9% AS vs 68.6% BB (single-feature per-sea-rank AUC 0.7715). A "
        "binary field has no monotone relativisation and quantile bucketing is degenerate, so it "
        "cannot be made sea-invariant; exclude it from the model input set"
    ),
}

# Vessel-size proxies: legitimate features, but the two seas carry different size mixes, so the
# raw value must be replaced by a per-sea quantile (B3 size-relativisation guidance).
SIZE_REL = {"draught_mean"}

# Candidates that are already scale-free / sea-relative by construction (see reasons below).
ALREADY_RELATIVE = {
    "wind_anomaly_z", "wave_anomaly_z", "cur_anomaly_z",
    "night_share", "dup_share", "cur_along_cog",
}
# NOTE (C3 cleanup): `frac_in_mpa` is deliberately NOT listed here. It is a point mass and is
# classified RELATIVISE by the point-mass rule, which runs before this branch; listing it here was
# dead code that invited the reading that it is an already-scale-free feature.

# Absolute distances in km are physically comparable but NOT sea-invariant: the two seas have
# different coastlines, port and MPA geometry, so the same value sits at a different quantile
# of each sea's distribution. These are always relativised, never used as raw km.
DIST_ABS = {
    "dist_nearest_port_km", "dist_nearest_anchorage_km", "dist_nearest_commercial_km",
    "dist_mpa_boundary_km", "dshore_mean", "dshore_min", "dshore_std",
}

TWIN = {
    "wind_mean": "wind_anomaly_z",
    "wave_mean": "wave_anomaly_z",
    "cur_mean": "cur_anomaly_z",
    "nearest_port_id": "dist_nearest_port_km",
    "mpa_zone_id": "frac_in_mpa, dist_mpa_boundary_km",
    "sector_code": "(none — sector grid is a per-sea vocabulary)",
    "lat_mean": "(none — no sea-free replacement for absolute position)",
    "lon_mean": "(none — no sea-free replacement for absolute position)",
    "last_port_id_asof": "days_since_prior_port_call",
    "track_month": "(none — calendar month is the shift itself)",
    "track_day": "(none — calendar day is the shift itself)",
}

REASONS = {
    "lat_mean": "raw latitude: AS~72E/BB~81E, direct sea fingerprint",
    "lon_mean": "raw longitude: KS ~0.99, direct sea fingerprint",
    "nearest_port_id": "raw port id is a per-sea vocabulary (P01-P06 vs P11-P16)",
    "sector_code": "raw sector id is a per-sea vocabulary (AS*/BB*)",
    "mpa_zone_id": "raw zone id is a per-sea vocabulary (ZAS*/ZBB*)",
    "wind_mean": "raw weather level is sea/season specific -> per-sea z (wind_anomaly_z)",
    "wave_mean": "raw weather level is sea/season specific -> per-sea z (wave_anomaly_z)",
    "cur_mean": "raw current level is sea/season specific -> per-sea z (cur_anomaly_z)",
    "track_month": "AS Jun-Aug vs BB Oct-Nov: the calendar month IS the shift",
    "track_day": "day-of-month carries the same seasonal shift",
    "last_port_id_asof": "raw port id from as-of port_calls is a per-sea vocabulary",
    "owner_fleet_size": "owner identity: fenced by the E2 owner guard; not a transferable feature",
    "vessel_type_code": "categorical registry type: use as categorical, fleet mix differs by sea",
    "flag_code": "categorical flag: use as categorical, flag mix differs by sea",
}


def relativise(m: pd.DataFrame, col: str) -> np.ndarray:
    """Per-sea z-score (AS statistics vs BB statistics, label-free, fitted per sea)."""
    s = m[col].astype(float)
    g = s.groupby(m["domain"])
    sd = g.transform("std")
    return ((s - g.transform("mean")) / sd.replace(0.0, np.nan)).to_numpy(dtype=float)


def relativise_rank(m: pd.DataFrame, col: str) -> np.ndarray:
    """Per-sea quantile rank in [0,1]: equalises each sea‘s marginal exactly (label-free)."""
    s = m[col].astype(float)
    return s.groupby(m["domain"]).rank(method="average", pct=True).to_numpy(dtype=float)


def build_sets(m: pd.DataFrame, ks: pd.Series, res: pd.Series):
    """DROP / RELATIVISE / KEEP for every candidate.

    Rules (data-driven, applied in this order):
      1. the mandated leaks (raw coordinates, raw venue IDs, raw weather, calendar) are DROP;
         owner identity is DROP because of the E2 owner guard;
      2. categorical registry fields are KEEP-as-categorical (only the mandated per-sea
         vocabularies are dropped; `vessel_type`/`flag` mixes differ but the codes are global);
      3. a value whose per-sea RANK is still separable (|AUC-0.5|>0.05) has a sea-specific
         point mass: monotone transforms cannot equalise it, so RELATIVISE by COARSENING into
         per-fold per-sea quantile buckets, never by using the raw value;
      4. absolute km is RELATIVISE to the per-sea quantile (coast/port/MPA geometry differs);
      5. otherwise KS>=0.10 -> RELATIVISE (per-sea quantile fitted per fold);
      6. else KEEP.
    `res` is the per-feature AUC of the per-sea rank against the domain.
    """
    decisions, reasons, twins = {}, {}, {}
    for name, family in FEATURES:
        k = float(ks.get(name, np.nan))
        r = float(res.get(name, np.nan))
        irreduc = np.isfinite(r) and abs(r - 0.5) > 0.05
        if name in MANDATED_DROP or name == "owner_fleet_size" or name in SPECIAL_DROP:
            decisions[name] = "DROP"
            reasons[name] = REASONS[name] if name in REASONS else SPECIAL_DROP[name]
        elif name in CATEGORICAL:
            decisions[name] = "KEEP"
            reasons[name] = (
                f"categorical registry code (global, never ordinal); mix differs between seas "
                f"(KS={k:.3f}) so use as categorical only"
            )
        elif irreduc:
            decisions[name] = "RELATIVISE"
            reasons[name] = (
                f"sea-specific point mass: per-sea rank still separates (residual AUC={r:.3f});"
                " coarsen into per-fold per-sea quantile buckets, never use the raw value"
            )
        elif name in SIZE_REL:
            decisions[name] = "RELATIVISE"
            reasons[name] = (
                f"vessel-size proxy; the seas carry different size mixes (KS={k:.3f}), so use the "
                "per-sea quantile fitted per fold (B3 size-relativisation guidance)"
            )
        elif name in DIST_ABS:
            decisions[name] = "RELATIVISE"
            reasons[name] = (
                f"absolute km is not sea-invariant (coast/port/MPA geometry differs; KS={k:.3f});"
                " use the per-sea quantile (rank) value, not raw km"
            )
        elif name in ALREADY_RELATIVE:
            decisions[name] = "KEEP"
            reasons[name] = f"already scale-free / sea-relative; KS={k:.3f} (small)"
        elif np.isfinite(k) and k >= 0.10:
            decisions[name] = "RELATIVISE"
            reasons[name] = (
                f"absolute scale shifts between seas (KS={k:.3f}); replace with the per-sea "
                "quantile fitted per fold, not the raw value"
            )
        else:
            decisions[name] = "KEEP"
            reasons[name] = f"stable across seas (KS={k:.3f}); safe as a numeric feature"
        twins[name] = TWIN.get(name, "")
    return decisions, reasons, twins


def as_xy(m: pd.DataFrame, feats: list[str]) -> pd.DataFrame:
    X = m[feats].copy()
    for c in feats:
        if c in CATEGORICAL:
            X[c] = X[c].astype(float).fillna(-1).astype("int32").astype("category")
        else:
            X[c] = X[c].astype(float)
    return X


def main() -> int:
    OUT_REPORTS.mkdir(parents=True, exist_ok=True)
    banner("C2 — LABEL-FREE adversarial validation (seed 20261210)")
    p(f"repo      : {REPO}")
    p(f"splits    : {dict((k, v[1]) for k, v in SPLITS.items())}")
    p("labels    : NEVER opened (no train_labels.csv / no label statistic of any kind)")

    banner("0. data integrity (read-only; baseline = A1_env_report.md §5)")
    baseline = {
        "train_pings.parquet": "92158e8ca63b833675ee09c5831e55fa",
        "unlabelled_pings.parquet": "324587a9e8ea364a7f683bcaf61a3b3a",
        "test_pings.parquet": "c984c15eca3a367dc93f348fa61ce5ba",
        "port_calls.csv": "006ddf2dc2058092f32a68430ad916ce",
        "ports.csv": "33c88ca114af4fad69afb310dca334e5",
        "protected_zones.csv": "6301dfaba6d833543e25dfb4022b086b",
        "sectors.csv": "11171f9f6237756c8b5b597f337c22cc",
        "vessels.csv": "6c28775d952e7e05397a6e77dc2d0978",
    }
    for fname, want in baseline.items():
        got = md5(REPO / fname)
        p(f"  {'OK ' if got == want else 'MISMATCH'} {fname:26s} {got}")

    banner("1. candidate feature matrix (all 65,000 ships)")
    m = build_matrix()
    p(f"  matrix: {len(m)} ships x {len(FEATURES)} candidate features")
    p("  ships per split: " + ", ".join(
        f"{k}={v}" for k, v in m.groupby("split")["ship_id"].size().items()))
    p(f"  ships per domain: " + ", ".join(
        f"{k}={v}" for k, v in m.groupby("domain")["ship_id"].size().items()))

    keep_cols = ["ship_id", "split", "domain", "track_start_utc"] + [f for f, _ in FEATURES]
    m[keep_cols].to_parquet(MATRIX_PATH, index=False, compression="zstd")
    p(f"  wrote {MATRIX_PATH.relative_to(REPO)} (md5 {md5(MATRIX_PATH)})")

    # ---------------- single-feature separability (KS) --------------------------------
    banner("2. per-feature AS/BB separability (KS, label-free)")
    asm = m[m["domain"] == 0]
    bbm = m[m["domain"] == 1]
    ks = pd.Series({f: ks_stat(asm[f].to_numpy(dtype=float), bbm[f].to_numpy(dtype=float))
                    for f, _ in FEATURES})
    feats_list = [f for f, _ in FEATURES]
    fam = pd.Series({f: fam_ for f, fam_ in FEATURES})
    tab = pd.DataFrame({
        "family": fam,
        "KS_AS_vs_BB": ks,
        "AS_mean": asm[feats_list].astype(float).mean(),
        "BB_mean": bbm[feats_list].astype(float).mean(),
    }).reindex(feats_list)
    p("  (mean columns for the categorical codes are code means, not ordinal magnitudes)")
    p(tab.sort_values("KS_AS_vs_BB", ascending=False).to_string(float_format=lambda v: f"{v:.4f}"))

    # residual separability of each feature after per-sea quantile ranking: exposes
    # point-mass features that monotone relativisation cannot equalise between the seas
    y_dom = m["domain"].to_numpy()
    res = pd.Series({f: roc_auc_score(y_dom, relativise_rank(m, f)) for f, _ in FEATURES})
    p("")
    p("  residual single-feature AUC after per-sea rank (0.5 = perfectly relativisable):")
    p(pd.DataFrame({"family": fam, "KS": ks, "rank_AUC": res})
      .reindex([x for x, _ in FEATURES])
      .sort_values("rank_AUC", key=lambda c: (c - 0.5).abs(), ascending=False)
      .head(15).to_string(float_format=lambda v: f"{v:.4f}"))

    decisions, reasons, twins = build_sets(m, ks, res)
    feats_all = [f for f, _ in FEATURES]
    feats_pruned = [f for f in feats_all if decisions[f] in ("KEEP", "RELATIVISE")]
    feats_rel = [f for f in feats_all if decisions[f] == "RELATIVISE"]
    dropped = [f for f in feats_all if decisions[f] == "DROP"]
    p("")
    p(f"  decisions: KEEP={sum(v == 'KEEP' for v in decisions.values())} "
      f"RELATIVISE={len(feats_rel)} DROP={len(dropped)}")
    p(f"  DROP      : {', '.join(sorted(dropped))}")

    # ---------------- adversarial runs -------------------------------------------------
    banner("3. adversarial discrimination AS=0 vs BB=1")
    X_all = as_xy(m, feats_all)
    y = m["domain"].to_numpy()
    groups = m["owner_id"].to_numpy()

    p("  [A] full candidate set  (StratifiedKFold 5, seed 20261210)")
    aucA, impA = cv_auc(X_all, y, None, CATEGORICAL)
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucA) +
      f"  mean={aucA.mean():.4f} sd={aucA.std(ddof=1):.4f}")

    p("  [A-grp] full candidate set, GroupKFold(5) by owner_id (sensitivity)")
    aucA_grp, _ = cv_auc(X_all, y, groups, CATEGORICAL)
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucA_grp) +
      f"  mean={aucA_grp.mean():.4f} sd={aucA_grp.std(ddof=1):.4f}")

    X_pruned = as_xy(m, feats_pruned)
    p("  [B] pruned set (DROP removed, values still absolute)")
    aucB, _ = cv_auc(X_pruned, y, None, [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucB) +
      f"  mean={aucB.mean():.4f} sd={aucB.std(ddof=1):.4f}")

    m_rel = m.copy()
    for f in feats_rel:
        m_rel[f] = relativise(m_rel, f)
    X_rel = as_xy(m_rel, feats_pruned)
    p("  [C] pruned + relativised set (RELATIVISE -> per-sea z-score)")
    aucC, impC = cv_auc(X_rel, y, None, [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucC) +
      f"  mean={aucC.mean():.4f} sd={aucC.std(ddof=1):.4f}")

    p("  [C-grp] pruned + relativised, GroupKFold(5) by owner_id (sensitivity)")
    aucC_grp, _ = cv_auc(X_rel, y, m["owner_id"].to_numpy(), [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucC_grp) +
      f"  mean={aucC_grp.mean():.4f} sd={aucC_grp.std(ddof=1):.4f}")

    m_rank = m.copy()
    for f in feats_rel:
        m_rank[f] = relativise_rank(m_rank, f)
    X_rank = as_xy(m_rank, feats_pruned)
    p("  [E] pruned + RANK-relativised set (RELATIVISE -> per-sea quantile rank)")
    aucE, impE = cv_auc(X_rank, y, m["owner_id"].to_numpy(), [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucE) +
      f"  mean={aucE.mean():.4f} sd={aucE.std(ddof=1):.4f}")

    X_final = as_xy(m_rank, feats_pruned)
    p("  [G] final manifest set: KEEP as-is + RELATIVISE as per-sea rank (DROP removed)")
    aucG, impG = cv_auc(X_final, y, None, [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucG) +
      f"  mean={aucG.mean():.4f} sd={aucG.std(ddof=1):.4f}")
    aucG_grp, _ = cv_auc(X_final, y, m["owner_id"].to_numpy(),
                         [c for c in CATEGORICAL if c in feats_pruned])
    p("      owner-GroupKFold: mean=" + f"{aucG_grp.mean():.4f} sd={aucG_grp.std(ddof=1):.4f}")

    # minimal mutually-independent representative set: one feature per functional family, all
    # rank-relativised. Quantifies the IRREDUCIBLE floor left by joint (multivariate) structure.
    feats_min = ["gap_gt1h_share", "length_m", "depth_mean", "dshore_min", "sog_mean"]
    X_min = as_xy(m_rank, feats_min)
    p("  [H] minimal independent set, rank-relativised (gap, size, depth, shore, speed)")
    aucH, _ = cv_auc(X_min, y, None, [])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucH) +
      f"  mean={aucH.mean():.4f} sd={aucH.std(ddof=1):.4f}")

    feats_keep_only = [f for f in feats_all if decisions[f] == "KEEP"]
    X_keep = as_xy(m, feats_keep_only)
    p("  [F] KEEP-only set (every RELATIVISE candidate dropped outright)")
    aucF, impF = cv_auc(X_keep, y, None, [c for c in CATEGORICAL if c in feats_keep_only])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucF) +
      f"  mean={aucF.mean():.4f} sd={aucF.std(ddof=1):.4f}")

    # within-BB sanity check: unlabelled vs test must be ~chance
    bb = m_rel["domain"].to_numpy() == 1
    y_san = (m_rel.loc[bb, "split"] == "test").to_numpy().astype(int)
    p("  [D] sanity: unlabelled vs test (both BB), pruned+relativised set")
    aucD, _ = cv_auc(X_rel[bb].reset_index(drop=True), y_san, None,
                     [c for c in CATEGORICAL if c in feats_pruned])
    p("      folds=" + " ".join(f"{a:.4f}" for a in aucD) +
      f"  mean={aucD.mean():.4f} sd={aucD.std(ddof=1):.4f}")

    # ---------------- importances ------------------------------------------------------
    banner("4. importances (gain, mean over folds of run A; permutation on held-out fold)")
    # permutation importance is only meaningful where the discriminator is NOT saturated:
    # on runs A-C (AUC ~1.0) permuting one feature cannot change the score, so it is measured
    # on the KEEP-only set (run F), where the model is genuinely imperfect (AUC ~0.80).
    permF, permF_sd = permutation_importance_run(
        X_keep, y, [c for c in CATEGORICAL if c in feats_keep_only])
    shareA = impA / impA.sum() if impA.sum() > 0 else impA * 0.0
    imp_tab = pd.DataFrame({
        "gain_A": impA.reindex(feats_all),
        "gain_share_A": shareA.reindex(feats_all),
        "perm_F": permF.reindex(feats_all),
        "perm_sd_F": pd.Series(permF_sd, index=permF.index).reindex(feats_all),
        "gain_C": impC.reindex(feats_all),
    }).fillna(0.0)
    p(imp_tab.sort_values("gain_A", ascending=False)
      .head(25).to_string(float_format=lambda v: f"{v:.5f}"))

    banner("5. residual separability after pruning + relativisation")
    p("  run C (per-sea z) top gain drivers still separating the seas:")
    p(impC.sort_values(ascending=False).head(15).to_string(float_format=lambda v: f"{v:.5f}"))
    p("")
    p("  run E (per-sea rank, exact marginal equalisation) top gain drivers:")
    p(impE.sort_values(ascending=False).head(15).to_string(float_format=lambda v: f"{v:.5f}"))
    p("")
    p("  run F (KEEP-only, no relativised candidates) top gain drivers:")
    p(impF.sort_values(ascending=False).head(15).to_string(float_format=lambda v: f"{v:.5f}"))

    # ---------------- manifest ---------------------------------------------------------
    banner("6. diagnosis: is the residual shift marginal or multivariate?")
    from sklearn.tree import DecisionTreeClassifier

    Xs = X_rank.iloc[::5].reset_index(drop=True)
    ys = y[::5]
    pairs = []
    cols = list(Xs.columns)
    for i, a in enumerate(cols):
        for b in cols[i + 1:]:
            clf = DecisionTreeClassifier(max_depth=3, random_state=SEED).fit(Xs[[a, b]], ys)
            pairs.append((float(roc_auc_score(ys, clf.predict_proba(Xs[[a, b]])[:, 1])), a, b))
    pairs.sort(reverse=True)
    p("  best 2-feature depth-3 trees on the rank-relativised set (joint structure probe):")
    for auc2, a, b in pairs[:8]:
        p(f"    {auc2:.4f}  {a} + {b}")

    # linear baseline on the same rank-relativised matrix (numeric columns only)
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import cross_val_predict

    num_cols = [c for c in cols if c not in CATEGORICAL]
    import warnings

    lin = LogisticRegression(max_iter=2000, random_state=SEED)
    with warnings.catch_warnings():
        # the ranked matrix is near-separable, so lbfgs hits max_iter; the result is still
        # deterministic and is only used as a linear baseline
        warnings.simplefilter("ignore")
        lin_pred = cross_val_predict(lin, Xs[num_cols], ys, cv=3, method="predict_proba")[:, 1]
    lin_auc = float(roc_auc_score(ys, lin_pred))

    # A candidate counts as GENUINELY CONTINUOUS only if it is (i) not categorical, (ii) not a
    # point mass after per-sea ranking (|rank-AUC - 0.5| <= 0.05) and (iii) not a low-cardinality
    # field (<= 10 distinct values, i.e. binary/count flags). Everything else is reported
    # separately as point-mass/binary — mixing the two was the C2-FIX defect.
    point_mass = set(res[((res - 0.5).abs() > 0.05)].index)
    low_card = {c for c in num_cols if Xs[c].nunique() <= 10}
    cont_cols = [c for c in num_cols if c not in point_mass and c not in low_card]
    single = pd.Series({c: float(roc_auc_score(ys, Xs[c].astype(float))) for c in cont_cols})
    p(f"  excluded from the continuous range (point mass / binary): "
      + ", ".join(sorted((point_mass | low_card) & set(num_cols))))
    p(f"  single-feature AUC on the rank-relativised PRUNED set, GENUINE CONTINUOUS "
      f"candidates only (n={len(cont_cols)}): min={single.min():.3f} ({single.idxmin()}) "
      f"median={single.median():.3f} max={single.max():.3f} ({single.idxmax()})")
    p("  point-mass / binary candidates (all candidates, decision shown) keep their "
      "separability after ranking — no monotone relativisation can equalise them:")
    for f in res.sort_values(key=lambda c: (c - 0.5).abs(), ascending=False).head(6).index:
        p(f"    {f:28s} rank-AUC={float(res[f]):.4f}  decision={decisions[f]}")
    p(f"  linear model (logistic regression, 3-fold) on the same ranked matrix: AUC={lin_auc:.4f}")
    p(f"  -> the best GENUINELY CONTINUOUS feature is {single.max() - 0.5:.3f} above chance "
      f"({single.idxmax()}), but pairs reach {pairs[0][0]:.3f} and a tree model "
      f"{aucG.mean():.4f}: the AS/BB difference is JOINT (multivariate), not marginal.")

    banner("7. manifest work/reports/c2_feature_manifest.csv")
    rows = []
    for f, family in FEATURES:
        rows.append({
            "feature": f,
            "family": family,
            "decision": decisions[f],
            "adversarial_gain_importance": round(float(impA.get(f, 0.0)), 4),
            "adversarial_gain_share": round(float(shareA.get(f, 0.0)), 6),
            "adversarial_perm_importance": round(float(permF.get(f, 0.0)), 6),
            "ks_as_vs_bb": round(float(ks.get(f, np.nan)), 4),
            "residual_auc_after_per_sea_rank": round(float(res.get(f, np.nan)), 4),
            "as_mean": round(float(asm[f].astype(float).mean()), 4),
            "bb_mean": round(float(bbm[f].astype(float).mean()), 4),
            "relativised_counterpart": twins[f],
            "reason": reasons[f],
        })
    man = pd.DataFrame(rows)
    order = {"DROP": 0, "RELATIVISE": 1, "KEEP": 2}
    man["_o"] = man["decision"].map(order)
    man = man.sort_values(["_o", "adversarial_gain_importance", "feature"],
                          ascending=[True, False, True], kind="mergesort").drop(columns="_o")
    man.to_csv(MANIFEST_PATH, index=False, lineterminator="\n")
    p("")
    p("  transfer-safe KEEP (use raw value):")
    p("    " + ", ".join(f for f in feats_all if decisions[f] == "KEEP"))
    p("  transfer-safe RELATIVISE (per-fold per-sea quantile only):")
    p("    " + ", ".join(feats_rel))
    p(f"  wrote {MANIFEST_PATH.relative_to(REPO)} ({len(man)} rows)")
    p(man[["feature", "family", "decision", "adversarial_gain_importance", "ks_as_vs_bb"]]
      .to_string(index=False, float_format=lambda v: f"{v:.4f}"))

    # ---------------- summary + log ----------------------------------------------------
    banner("8. AUC ladder")
    ladder = [
        ("A  full candidate set", aucA),
        ("A' full, owner-GroupKFold", aucA_grp),
        ("B  pruned (absolute values)", aucB),
        ("C  pruned + per-sea z", aucC),
        ("C' pruned + per-sea z, owner-GroupKFold", aucC_grp),
        ("E  pruned + per-sea rank, owner-GroupKFold", aucE),
        ("F  KEEP-only (all RELATIVISE dropped)", aucF),
        ("G  final manifest set (KEEP + RELATIVISE=rank)", aucG),
        ("G' final manifest set, owner-GroupKFold", aucG_grp),
        ("H  minimal independent set (5 feats, rank)", aucH),
        ("D  sanity: unlabelled vs test (BB only)", aucD),
    ]
    p(f"{'variant':46s} {'mean AUC':>9s} {'sd':>7s} {'min':>7s} {'max':>7s}")
    for name, a in ladder:
        p(f"{name:46s} {a.mean():9.4f} {a.std(ddof=1):7.4f} {a.min():7.4f} {a.max():7.4f}")
    p("")
    p(f"  residual AUC (C, per-sea z)    = {aucC.mean():.4f} +- {aucC.std(ddof=1):.4f}  "
      f"(drop from A: {aucA.mean() - aucC.mean():.4f})")
    p(f"  residual AUC (E, per-sea rank) = {aucE.mean():.4f} +- {aucE.std(ddof=1):.4f}  "
      f"(drop from A: {aucA.mean() - aucE.mean():.4f})")
    p(f"  residual AUC (F, KEEP-only)    = {aucF.mean():.4f} +- {aucF.std(ddof=1):.4f}  "
      f"(drop from A: {aucA.mean() - aucF.mean():.4f})")
    p(f"  RESIDUAL AUC (G, manifest set) = {aucG.mean():.4f} +- {aucG.std(ddof=1):.4f}  "
      f"(drop from A: {aucA.mean() - aucG.mean():.4f})")
    p(f"  residual AUC (H, 5 feats only) = {aucH.mean():.4f} +- {aucH.std(ddof=1):.4f}  "
      f"(drop from A: {aucA.mean() - aucH.mean():.4f})")

    LOG_PATH.write_text("\n".join(_LOG) + "\n", encoding="utf-8", newline="\n")
    print(f"\nlog written: {LOG_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
