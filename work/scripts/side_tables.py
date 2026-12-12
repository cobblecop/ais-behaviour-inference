#!/usr/bin/env python
"""SIDE-TABLES (FINAL-PUSH Stage B) — new label-free as-of side-table features + retrain.

LABEL DISCIPLINE (W-FP-1 / E1-E10): every feature is built from PINGS and the static side tables
(protected_zones, licences, port_calls, registry_history, vessels, ports, sectors) ONLY, using an
as-of cut at each ship's track start (ts_start). No train_labels value is ever a feature; labels
are used only as the supervised target / evaluation reference for TRAIN ships. No test/unlabelled
labels, no sample_submission labels, no leaderboard, no external data. No source data is modified.
outputs/submission.csv is NEVER overwritten; a candidate outputs/submission_sidetables.csv is
written only if a bootstrap CI excludes 0.

Phase 1 builds work/features/side_tables.parquet (65,000 x k new features), aligned to all ships.
Phase 2 (STAGE_B_MODEL=1 or --model) retrains LGBM-A/LGBM-B/XGB on the KEEP fe1 features + Group 8
embeddings + these new side features, soft-votes them, runs nested Section 5 multipliers + rescue
OVR, and compares to 0.3844 with a paired bootstrap (1,000, seed 20261210).

Run (repo root): uv run work/scripts/side_tables.py
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from shapely import contains_xy, distance
from shapely.geometry import Polygon

REPO = Path(__file__).resolve().parents[2]
FEAT = REPO / "work" / "features"
OUT = REPO / "work" / "reports"
SEED = 20261210
N_MPA_SAMPLE = int(os.environ.get("SIDE_MPA_SAMPLE", "120"))
FOC_FLAGS = {"PA", "LR", "MH", "MT", "CY", "BS", "KH", "TG", "VU", "BZ", "SL", "CM", "GA",
             "PW", "TZ", "ST", "KN", "VC", "AG", "BB"}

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


def load_zones() -> dict[str, Polygon]:
    z = pd.read_csv(REPO / "protected_zones.csv").sort_values(["zone_id", "vertex"])
    zones = {}
    for zid, g in z.groupby("zone_id"):
        pts = list(zip(g["lon"].to_numpy(float), g["lat"].to_numpy(float)))
        if len(pts) >= 3:
            poly = Polygon(pts)
            if poly.is_valid and poly.area > 0:
                zones[zid] = poly
    return zones


def build_mpa(ships: np.ndarray, ts_start: pd.Series) -> pd.DataFrame:
    zones = load_zones()
    p(f"  MPA: {len(zones)} valid polygons; sampling up to {N_MPA_SAMPLE} pings/ship")
    pings = []
    for name in ("train", "test", "unlabelled"):
        d = pd.read_parquet(REPO / f"{name}_pings.parquet", columns=["ship_id", "ts", "lat", "lon", "sog"])
        pings.append(d)
    pg = pd.concat(pings, ignore_index=True)
    pg = pg.drop_duplicates(["ship_id", "ts"]).sort_values(["ship_id", "ts"], kind="mergesort")
    rng = np.random.default_rng(SEED)
    rows = []
    t0 = time.time()
    # group positions once
    grp = pg.groupby("ship_id", sort=False)
    ship_lat, ship_lon, ship_sog, ship_ts = [], [], [], []
    order = []
    for sid, g in grp:
        n = len(g)
        if n == 0:
            continue
        k = min(N_MPA_SAMPLE, n)
        idx = np.linspace(0, n - 1, k).round().astype(int)
        order.append((sid, idx))
        ship_lat.append(g["lat"].to_numpy(float)[idx])
        ship_lon.append(g["lon"].to_numpy(float)[idx])
        ship_sog.append(g["sog"].to_numpy(float)[idx])
        ship_ts.append(g["ts"].to_numpy(np.int64)[idx])
    lat = np.concatenate(ship_lat) if ship_lat else np.array([])
    lon = np.concatenate(ship_lon) if ship_lon else np.array([])
    sog = np.concatenate(ship_sog) if ship_sog else np.array([])
    tss = np.concatenate(ship_ts) if ship_ts else np.array([])
    inside = np.zeros(len(lat), dtype=bool)
    for poly in zones.values():
        inside |= contains_xy(poly, lon, lat)
    counts = np.array([len(x[1]) for x in order], dtype=float)
    starts = np.concatenate([[0], np.cumsum(counts).astype(int)[:-1]]) if len(counts) else np.array([], int)
    slow = sog < 4.0
    fishy = (sog >= 1.0) & (sog <= 6.0)
    hour = ((tss % 86400) // 3600)
    night = (hour < 6) | (hour >= 18)
    mpa = pd.DataFrame(dict(ship_id=[x[0] for x in order],
                            mpa_ping_share=np.add.reduceat(inside.astype(float), starts) / counts,
                            mpa_slow_share=np.add.reduceat((inside & slow).astype(float), starts) / counts,
                            mpa_fishing_proxy_share=np.add.reduceat((inside & fishy).astype(float), starts) / counts,
                            mpa_night_slow_share=np.add.reduceat((inside & night & slow).astype(float), starts) / counts,
                            mpa_ping_frac=counts)) if len(order) else pd.DataFrame(columns=["ship_id"])
    # centroid distance to nearest zone boundary (per-ship mean position)
    mean_lat = np.add.reduceat(lat, starts) / counts if len(order) else np.array([])
    mean_lon = np.add.reduceat(lon, starts) / counts if len(order) else np.array([])
    from shapely.geometry import Point
    md = np.full(len(order), np.nan)
    for i in range(len(order)):
        pt = Point(mean_lon[i], mean_lat[i])
        md[i] = min(distance(poly.boundary, pt) for poly in zones.values()) if zones else np.nan
    mpa["mpa_min_boundary_deg"] = md
    p(f"  MPA features built for {len(mpa)} ships in {time.time() - t0:.0f}s")
    return mpa


VESSEL_FISHING = {"fishing"}
FISH_GEARS = {"trawl", "longline", "purse", "seine", "gillnet", "trap", "dredge", "pole",
              "hand", "trolling", "jig", "net", "hook"}


def build_licences(ships: np.ndarray, ts_start: pd.Series) -> pd.DataFrame:
    lic = pd.read_csv(REPO / "licences.csv")
    lic["valid_from"] = pd.to_datetime(lic["valid_from"], errors="coerce")
    lic["valid_to"] = pd.to_datetime(lic["valid_to"], errors="coerce")
    ves = pd.read_csv(REPO / "vessels.csv")[["ship_id", "vessel_type"]]
    vtype = ves.set_index("ship_id")["vessel_type"].to_dict()
    ts = ts_start.to_dict()
    rows = []
    for sid, g in lic.groupby("ship_id"):
        t = ts.get(sid)
        if t is None:
            continue
        asof = pd.Timestamp(t, unit="s")
        active = g[(g["valid_from"] <= asof) & (g["valid_to"] >= asof)]
        sectors = active["sector_id"].dropna().unique()
        gears = active["gear"].dropna().unique()
        # gear entropy over active licence rows
        if len(active):
            vc = active["gear"].value_counts(normalize=True)
            gear_entropy = float(-(vc * np.log(vc)).sum())
            days_to_exp = float((active["valid_to"].max() - asof).days)
        else:
            gear_entropy, days_to_exp = 0.0, -1.0
        vt = vtype.get(sid, "")
        is_fishing_vessel = vt in VESSEL_FISHING
        has_fish_gear = any(str(x).lower() in FISH_GEARS for x in gears)
        has_nonfish_gear = any(str(x).lower() not in FISH_GEARS for x in gears)
        mismatch = float((is_fishing_vessel and has_nonfish_gear and not has_fish_gear)
                         or ((not is_fishing_vessel) and has_fish_gear))
        rows.append(dict(ship_id=sid,
                         lic_asof_rows=int(len(active)),
                         lic_asof_n_gears=int(len(gears)),
                         lic_asof_n_sectors=int(len(sectors)),
                         lic_gear_entropy=gear_entropy,
                         lic_days_to_expiry=days_to_exp,
                         lic_gear_vessel_mismatch=mismatch,
                         lic_has_fish_gear=float(has_fish_gear),
                         lic_expired_asof=int((g["valid_to"] < asof).sum())))
    cols = ["ship_id", "lic_asof_rows", "lic_asof_n_gears", "lic_asof_n_sectors",
            "lic_gear_entropy", "lic_days_to_expiry", "lic_gear_vessel_mismatch",
            "lic_has_fish_gear", "lic_expired_asof"]
    return pd.DataFrame(rows, columns=cols)


def build_port_calls(ships: np.ndarray, ts_start: pd.Series) -> pd.DataFrame:
    pc = pd.read_csv(REPO / "port_calls.csv")
    pc["arrival"] = pd.to_datetime(pc["arrival"], errors="coerce", utc=True)
    pc["departure"] = pd.to_datetime(pc["departure"], errors="coerce", utc=True)
    ports = pd.read_csv(REPO / "ports.csv").set_index("port_id")
    kind = ports["kind"].to_dict()
    ts = ts_start.to_dict()
    rows = []
    for sid, g in pc.groupby("ship_id"):
        t = ts.get(sid)
        if t is None:
            continue
        asof = pd.Timestamp(t, unit="s", tz="UTC")
        g = g[g["departure"] <= asof].sort_values("arrival")
        if len(g) == 0:
            rows.append(dict(ship_id=sid, pc_n_calls=0, pc_n_ports=0, pc_repeat_share=0.0,
                             pc_dur_mean_h=0.0, pc_days_since_last=np.nan,
                             pc_days_since_first=np.nan, pc_cross_region_share=0.0,
                             pc_anchor_calls=0.0, pc_last_is_anchor=0.0, pc_last_is_commercial=0.0))
            continue
        pids = g["port_id"].to_numpy()
        vc = pd.Series(pids).value_counts()
        repeat = float((vc > 1).sum()) / max(len(vc), 1)
        dur = (g["departure"] - g["arrival"]).dt.total_seconds() / 3600.0
        last = g.iloc[-1]
        last_kind = str(kind.get(last["port_id"], ""))
        regions = set(str(ports.loc[pid, "region"]) for pid in pids if pid in ports.index)
        rows.append(dict(ship_id=sid,
                         pc_n_calls=int(len(g)),
                         pc_n_ports=int(len(vc)),
                         pc_repeat_share=repeat,
                         pc_dur_mean_h=float(np.nanmean(dur.to_numpy())) if len(dur) else 0.0,
                         pc_days_since_last=float((asof - last["departure"]).total_seconds() / 86400.0),
                         pc_days_since_first=float((asof - g.iloc[0]["arrival"]).total_seconds() / 86400.0),
                         pc_cross_region_share=float(len(regions) / max(len(vc), 1)),
                         pc_anchor_calls=float(sum(1 for pid in pids if kind.get(pid) == "anchor")),
                         pc_last_is_anchor=float(last_kind == "anchor"),
                         pc_last_is_commercial=float(last_kind == "commercial")))
    cols = ["ship_id", "pc_n_calls", "pc_n_ports", "pc_repeat_share", "pc_dur_mean_h",
            "pc_days_since_last", "pc_days_since_first", "pc_cross_region_share",
            "pc_anchor_calls", "pc_last_is_anchor", "pc_last_is_commercial"]
    return pd.DataFrame(rows, columns=cols)


def build_registry(ships: np.ndarray, ts_start: pd.Series) -> pd.DataFrame:
    reg = pd.read_csv(REPO / "registry_history.csv")
    reg["date"] = pd.to_datetime(reg["date"], errors="coerce")
    ts = ts_start.to_dict()
    rows = []
    for sid, g in reg.groupby("ship_id"):
        t = ts.get(sid)
        if t is None:
            continue
        asof = pd.Timestamp(t, unit="s")
        g = g[g["date"] <= asof].sort_values("date")
        n = len(g)
        if n == 0:
            rows.append(dict(ship_id=sid, reg_n_asof=0, reg_flag_changes_asof=0,
                             reg_name_changes_asof=0, reg_n_distinct_flags=0,
                             reg_velocity=0.0, reg_days_since_first=np.nan,
                             reg_foc_transition=0.0, reg_field_entropy=0.0))
            continue
        flag_changes = g[g["field"] == "flag"]
        name_changes = g[g["field"] == "name"]
        flags = set(flag_changes["new_value"].dropna().astype(str)) | \
            set(flag_changes["old_value"].dropna().astype(str))
        days_since_first = float((asof - g.iloc[0]["date"]).total_seconds() / 86400.0)
        years = max(days_since_first / 365.25, 1.0 / 365.25)
        fields = g["field"].value_counts(normalize=True)
        ent = float(-(fields * np.log(fields)).sum())
        foc = float(any(str(v) in FOC_FLAGS for v in flag_changes["new_value"].dropna()))
        rows.append(dict(ship_id=sid, reg_n_asof=int(n),
                         reg_flag_changes_asof=int(len(flag_changes)),
                         reg_name_changes_asof=int(len(name_changes)),
                         reg_n_distinct_flags=int(len(flags)),
                         reg_velocity=float(n / years),
                         reg_days_since_first=days_since_first,
                         reg_foc_transition=foc,
                         reg_field_entropy=ent))
    cols = ["ship_id", "reg_n_asof", "reg_flag_changes_asof", "reg_name_changes_asof",
            "reg_n_distinct_flags", "reg_velocity", "reg_days_since_first",
            "reg_foc_transition", "reg_field_entropy"]
    return pd.DataFrame(rows, columns=cols)


def build_vessels_owner(all_ships: pd.DataFrame) -> pd.DataFrame:
    ves = pd.read_csv(REPO / "vessels.csv")
    ves = ves.drop_duplicates("ship_id")
    reg = pd.read_csv(REPO / "registry_history.csv")
    flag_changes = reg[reg["field"] == "flag"].groupby("ship_id").size().rename("n_flag_changes_all")
    v = ves.merge(flag_changes, left_on="ship_id", right_index=True, how="left")
    v["n_flag_changes_all"] = v["n_flag_changes_all"].fillna(0)
    v["is_foc"] = v["flag"].astype(str).isin(FOC_FLAGS).astype(float)
    v["imo_missing"] = (v["has_imo"].fillna(0) == 0).astype(float)
    # owner network
    own = v.groupby("owner_id").agg(owner_fleet_size=("ship_id", "nunique"),
                                    owner_flag_diversity=("flag", "nunique"),
                                    owner_foc_share=("is_foc", "mean"),
                                    owner_n_flag_changers=("n_flag_changes_all", lambda s: int((s > 0).sum())),
                                    owner_mean_year=("year_built", "mean")).reset_index()
    flg = v.groupby("flag").agg(flag_fleet_size=("ship_id", "nunique")).reset_index()
    v = v.merge(own, on="owner_id", how="left").merge(flg, on="flag", how="left")
    out = v[["ship_id", "owner_fleet_size", "owner_flag_diversity", "owner_foc_share",
             "owner_n_flag_changers", "owner_mean_year", "flag_fleet_size", "imo_missing",
             "is_foc"]].copy()
    return all_ships[["ship_id"]].merge(out, on="ship_id", how="left")


def build_features() -> pd.DataFrame:
    banner("SIDE-TABLES — building new label-free as-of features (65k)")
    raw = pd.read_parquet(FEAT / "fe1_raw_components.parquet", columns=["ship_id", "split", "ts_start"])
    ships = raw["ship_id"].to_numpy()
    ts_start = raw.set_index("ship_id")["ts_start"]
    t0 = time.time()
    mpa = build_mpa(ships, ts_start)
    lic = build_licences(ships, ts_start)
    pc = build_port_calls(ships, ts_start)
    reg = build_registry(ships, ts_start)
    all_ships = raw[["ship_id", "split"]].copy()
    vo = build_vessels_owner(all_ships)
    df = all_ships.merge(mpa, on="ship_id", how="left").merge(lic, on="ship_id", how="left") \
        .merge(pc, on="ship_id", how="left").merge(reg, on="ship_id", how="left") \
        .merge(vo, on="ship_id", how="left")
    feat_cols = [c for c in df.columns if c not in ("ship_id", "split")]
    df[feat_cols] = df[feat_cols].fillna(-1.0)
    df[feat_cols] = df[feat_cols].replace([np.inf, -np.inf], -1.0)
    FEAT.mkdir(parents=True, exist_ok=True)
    df.to_parquet(FEAT / "side_tables.parquet", index=False, compression="zstd")
    p(f"  wrote {FEAT / 'side_tables.parquet'} shape={df.shape} n_new_features={len(feat_cols)} "
      f"in {time.time() - t0:.0f}s")
    p(f"  new features: {feat_cols}")
    return df


def main() -> int:
    os.environ.setdefault("SIDE_BUILD", "1")
    df = build_features()
    if len(sys.argv) > 1 and sys.argv[1] == "--model" or os.environ.get("STAGE_B_MODEL") == "1":
        import stage_b_model  # noqa: F401  (phase-2 lives in work/scripts/stage_b_model.py)
    return 0


if __name__ == "__main__":
    sys.exit(main())
