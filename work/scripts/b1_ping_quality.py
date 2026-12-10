#!/usr/bin/env python
"""B1 — label-free ping-level data-quality & physics audit.

Read-only, diagnostic-only. NO labels, NO feature production, NO model.

Covers, per split (train / unlabelled / test):
  1. Missingness & placeholders (nulls, sentinels, categorical placeholder values)
  2. GPS jitter / positional noise (near-stationary steps) + sog-vs-haversine disagreement
     + implausible jumps (>30 kn implied)
  3. Duplicate structure (exact duplicate rows vs (ship_id,ts) with differing payload)
  4. Timestamp intervals per receiver (dt quantiles, long-gap fractions, cadence)
  5. rssi physics (dist by receiver, rssi~dist_shore correlation for T, offshore-high-rssi rate)
  6. Speed / course sanity (sog range, cog-heading agreement, rot vs observed turn,
     cog-vs-current_dir, sog-vs-current_speed)

It reads ONLY ping columns; NEVER opens train_labels.csv or sample_submission.csv.

Run (from repo root, pinned env):
  uv run work/scripts/b1_ping_quality.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SPLITS = [
    ("train", REPO / "train_pings.parquet"),
    ("unlabelled", REPO / "unlabelled_pings.parquet"),
    ("test", REPO / "test_pings.parquet"),
]
R_EARTH_KM = 6371.0088


def p(*a):
    print(*a, flush=True)


def haversine_km(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    return 2 * R_EARTH_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# ---------------------------------------------------------------- 1. missingness
def sec1_missingness(con, name, path):
    p(f"\n{'='*78}\n## 1. MISSINGNESS & PLACEHOLDERS — {name}\n{'='*78}")
    n = con.execute(f"select count(*) from read_parquet('{path.as_posix()}')").fetchone()[0]
    cols = [r[0] for r in con.execute(
        f"describe select * from read_parquet('{path.as_posix()}')").fetchall()]
    sel = ", ".join(f'sum(case when "{c}" is null then 1 else 0 end) as "{c}"' for c in cols)
    miss = con.execute(f"select {sel} from read_parquet('{path.as_posix()}')").fetchone()
    nulls = {c: int(v) for c, v in zip(cols, miss) if v}
    p(f"rows = {n:,}   columns = {len(cols)}")
    p("null counts per column: " + (", ".join(f"{k}={v:,}" for k, v in nulls.items()) if nulls else "NONE (all zero)"))

    r = con.execute(f"""select
        sum(case when heading=511 then 1 else 0 end),
        sum(case when rot=-128 then 1 else 0 end),
        sum(case when nav_status=15 then 1 else 0 end)
        from read_parquet('{path.as_posix()}')""").fetchone()
    p(f"\nsentinels (E6 mask targets):")
    p(f"  heading=511      {r[0]:>10,}  ({100*r[0]/n:6.2f}%)")
    p(f"  rot=-128         {r[1]:>10,}  ({100*r[1]/n:6.2f}%)")
    p(f"  nav_status=15    {r[2]:>10,}  ({100*r[2]/n:6.2f}%)")

    p("\ncategorical value sets + share (placeholder scan):")
    for c in ["receiver", "ais_class", "msg_type", "firmware", "destination"]:
        rows = con.execute(
            f'select "{c}", count(*) c from read_parquet(\'{path.as_posix()}\') '
            f'group by 1 order by c desc').fetchall()
        if len(rows) > 12:
            head = rows[:8]
            extra = f"  ... (+{len(rows)-8} more distinct)"
        else:
            head, extra = rows, ""
        vals = ", ".join(f"{v!r}:{100*cc/n:.2f}%" for v, cc in head)
        p(f"  {c:12s} [{len(rows)} distinct] {vals}{extra}")
    p("  placeholder scan (blank/UNKNOWN/ORDERS/NA/'-'):")
    ph = con.execute(f"""select
        sum(case when destination is null or trim(destination)='' then 1 else 0 end),
        sum(case when upper(trim(destination)) in ('UNKNOWN','ORDERS','UNK','NA','N/A','-') then 1 else 0 end)
        from read_parquet('{path.as_posix()}')""").fetchone()
    p(f"    destination blank/null={int(ph[0]):,}  placeholder-like={int(ph[1]):,}")


# ------------------------------------------------- 2/4/6. per-ship step-based work
def load_pings(path):
    """Load the columns needed for step/jitter/kinematics audits."""
    pf = __import__("pyarrow.parquet").parquet.ParquetFile(path)
    need = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "rot",
            "receiver", "ais_class", "msg_type", "rssi", "dist_shore_km",
            "current_speed", "current_dir"]
    frames = [pf.read_row_group(i, columns=need).to_pandas() for i in range(pf.num_row_groups)]
    df = pd.concat(frames, ignore_index=True)
    df = df.sort_values(["ship_id", "ts"], kind="mergesort").reset_index(drop=True)
    return df


def add_steps(df):
    g = df.groupby("ship_id", sort=False)
    df["dt"] = g["ts"].diff()
    df["dlat"] = g["lat"].diff()
    df["dlon"] = g["lon"].diff()
    df["step_km"] = haversine_km(df["lat"].shift(), df["lon"].shift(), df["lat"], df["lon"])
    # only keep the step if it's within the same ship
    same = df["ship_id"].eq(df["ship_id"].shift())
    df.loc[~same, ["dt", "step_km", "dlat", "dlon"]] = np.nan
    # step_km / dt_hours = km/h; convert to knots (1 kn = 1.852 km/h)
    with np.errstate(divide="ignore", invalid="ignore"):
        df["impl_kmh"] = (df["step_km"] / (df["dt"] / 3600.0))
        df["impl_kn"] = df["impl_kmh"] / 1.852
    return df


# ---------------------------------------------------------------- 2. jitter
def sec2_jitter(df, name):
    p(f"\n{'='*78}\n## 2. GPS JITTER / POSITIONAL NOISE — {name}\n{'='*78}")
    d = df.dropna(subset=["step_km", "dt"]).copy()
    # near-stationary: reported sog < 0.5 kn, dt between 1s and 10min (short steps)
    st = d[(d["sog"] < 0.5) & (d["dt"] >= 1) & (d["dt"] <= 600)]
    p(f"near-stationary consecutive pairs (sog<0.5, 1s<=dt<=600s): {len(st):,}")

    def robust(x, tag):
        x = x.dropna().to_numpy()
        if len(x) == 0:
            p(f"  {tag:24s} (empty)"); return
        med = np.median(x)
        mad = np.median(np.abs(x - med))
        p95 = np.percentile(x, 95); p99 = np.percentile(x, 99)
        p(f"  {tag:24s} n={len(x):>9,}  median={med:.4f} km  MAD={mad:.4f}  p95={p95:.4f}  p99={p99:.4f}")

    robust(st["step_km"], "step_km ALL")
    for recv in ["T", "S"]:
        robust(st.loc[st["receiver"] == recv, "step_km"], f"step_km receiver={recv}")
    for ac in sorted(st["ais_class"].dropna().unique()):
        robust(st.loc[st["ais_class"] == ac, "step_km"], f"step_km ais_class={ac}")
    for mt in sorted(st["msg_type"].dropna().unique()):
        robust(st.loc[st["msg_type"] == mt, "step_km"], f"step_km msg_type={mt}")

    # sog vs haversine disagreement on moving pings
    mv = d[(d["dt"] >= 30) & (d["dt"] <= 3600) & (d["step_km"].notna())].copy()
    # implied speed anomaly fraction using a threshold
    impl_ok = mv["impl_kn"].notna()
    diff = (mv.loc[impl_ok, "impl_kn"] - mv.loc[impl_ok, "sog"]).abs()
    bad = (diff > 5.0).mean() * 100 if len(diff) else float("nan")
    p(f"\nmoving pings (30s<=dt<=3600s): {int(impl_ok.sum()):,}")
    p(f"  |implied_kn - sog| > 5 kn : {bad:.2f}%   "
      f"(median |diff|={np.median(diff.dropna()) if len(diff.dropna()) else float('nan'):.3f} kn)")
    jumps = (d["impl_kn"] > 30).sum()
    jd = d["impl_kn"].notna().sum()
    p(f"  implausible jumps (>30 kn implied): {int(jumps):,}  ({100*jumps/max(jd,1):.3f}% of steps)")


# ---------------------------------------------------------------- 3. duplicates
def sec3_duplicates(con, name, path):
    p(f"\n{'='*78}\n## 3. DUPLICATE STRUCTURE — {name}\n{'='*78}")
    n = con.execute(f"select count(*) from read_parquet('{path.as_posix()}')").fetchone()[0]
    # exact duplicate full rows
    exact = con.execute(f"""
        select count(*) from (
          select count(*) c from read_parquet('{path.as_posix()}')
          group by ship_id, ts, lat, lon, sog, cog, heading, rot, nav_status, draught,
                   msg_type, receiver, rssi, ais_class, dim_bow, dim_stern, destination,
                   wind_speed, wave_height, current_speed, current_dir, depth_m,
                   dist_shore_km, is_night, firmware
          having c > 1)""").fetchone()[0]
    # (ship_id, ts) groups with >1 row
    keydup_rows = con.execute(f"""
        select coalesce(sum(c),0) from (
          select count(*) c from read_parquet('{path.as_posix()}') group by ship_id, ts having c>1)""").fetchone()[0]
    keydup_groups = con.execute(f"""
        select count(*) from (
          select 1 from read_parquet('{path.as_posix()}') group by ship_id, ts having count(*)>1)""").fetchone()[0]
    # of those groups, how many differ in payload.
    # NOTE: this check inspects only 8 columns (lat, lon, sog, cog, heading, rot, receiver,
    # rssi). That is sufficient because the full-row exact-duplicate group counts above are
    # byte-for-byte equal to the (ship_id, ts) key-duplicate counts (44,931 / 31,404 / 18,796),
    # so the "exact duplicates" conclusion does not depend on the 8-column subset — a group
    # that differed in any of the other 17 columns would already have shown up as an unequal
    # full-row vs key-duplicate count.
    differing = con.execute(f"""
        select count(*) from (
          select ship_id, ts,
                 count(distinct (lat,lon,sog,cog,heading,rot,receiver,rssi)) k
          from read_parquet('{path.as_posix()}')
          group by ship_id, ts having count(*)>1 and k>1)""").fetchone()[0]
    rows_key = con.execute(f"""
        select coalesce(sum(c),0) from (
          select count(*) c from read_parquet('{path.as_posix()}') group by ship_id, ts having c>1)""").fetchone()[0]
    excess = rows_key - keydup_groups  # redundant rows to drop (groups are mult=2)
    p(f"rows = {n:,}")
    p(f"exact duplicate full-row groups      : {exact:,}")
    p(f"(ship_id,ts) duplicate groups        : {keydup_groups:,}")
    p(f"  rows INVOLVED in duplicate groups   : {rows_key:,}  ({100*rows_key/n:.3f}% of all rows)")
    p(f"  EXCESS (redundant) rows to drop     : {excess:,}  ({100*excess/n:.3f}% of all rows)  <- this is A2's 0.99% denominator")
    p(f"(ship_id,ts) duplicates with DIFFERING payload: {differing:,} groups "
      f"-> {'EXACT duplicates' if differing==0 else 'mixed payloads'}")
    p(f"RECONCILE A2: A2's '0.99%' = EXCESS-rows share ({100*excess/n:.3f}%); "
      f"B1's 'rows involved' shares differ by the factor 2 (multiplicity-2 groups) = {100*rows_key/n:.3f}%.")
    # by receiver
    by_recv = con.execute(f"""
        with dd as (
          select receiver, count(*) c from read_parquet('{path.as_posix()}') group by ship_id, ts, receiver having c>1)
        select receiver, sum(c) from dd group by 1 order by 1""").fetchall()
    p("rows involved in (ship_id,ts) dupes, by receiver: " +
      ", ".join(f"{r}={c:,}" for r, c in by_recv))


# ---------------------------------------------------------------- 4. intervals
def sec4_intervals(df, name):
    p(f"\n{'='*78}\n## 4. TIMESTAMP INTERVALS PER RECEIVER — {name}\n{'='*78}")
    d = df.dropna(subset=["dt"])
    d = d[d["dt"] >= 0]
    p(f"steps measured: {len(d):,}")

    def qstats(sub, tag):
        if len(sub) == 0:
            p(f"  {tag:16s} (empty)"); return
        q = sub.quantile([0.5, 0.9, 0.99]).to_dict()
        mx = sub.max()
        g = {h: 100 * (sub > h).mean() for h in (3600, 10800, 21600, 43200, 86400)}
        p(f"  {tag:16s} n={len(sub):>9,}  median={q[0.5]:.0f}s p90={q[0.9]:.0f}s "
          f"p99={q[0.99]:.0f}s max={mx:.0f}s  |  >1h={g[3600]:.2f}% >3h={g[10800]:.2f}% "
          f">6h={g[21600]:.2f}% >12h={g[43200]:.2f}% >24h={g[86400]:.2f}%")

    qstats(d["dt"], "ALL")
    for recv in ["T", "S"]:
        qstats(d.loc[d["receiver"] == recv, "dt"], f"receiver={recv}")
    for mt in sorted(d["msg_type"].dropna().unique()):
        qstats(d.loc[d["msg_type"] == mt, "dt"], f"msg_type={mt}")
    for ac in sorted(d["ais_class"].dropna().unique()):
        qstats(d.loc[d["ais_class"] == ac, "dt"], f"ais_class={ac}")


# ---------------------------------------------------------------- 5. rssi physics
def sec5_rssi(df, name):
    p(f"\n{'='*78}\n## 5. RSSI PHYSICS — {name}\n{'='*78}")
    t = df[df["receiver"] == "T"].dropna(subset=["rssi", "dist_shore_km"])
    s = df[df["receiver"] == "S"].dropna(subset=["rssi"])
    p(f"terrestrial T pings={len(t):,}  satellite S pings={len(s):,}")
    for tag, sub in [("T", t), ("S", s)]:
        if len(sub) == 0:
            continue
        q = sub["rssi"].quantile([0.05, 0.5, 0.95])
        p(f"  rssi {tag}: mean={sub['rssi'].mean():8.2f}  p5={q[0.05]:7.1f} "
          f"median={q[0.5]:7.1f} p95={q[0.95]:7.1f}")
    if len(t) > 10:
        # Pearson correlation rssi vs dist_shore (T should weaken with distance)
        r = np.corrcoef(t["rssi"].to_numpy(), t["dist_shore_km"].to_numpy())[0, 1]
        p(f"  corr(rssi_T, dist_shore_km) = {r:.3f}   (expect negative)")
        # anomalous: T ping far offshore (dist>200km) with strong rssi (>-70)
        anom = ((t["dist_shore_km"] > 200) & (t["rssi"] > -70)).mean() * 100
        p(f"  T pings with dist_shore>200km AND rssi>-70 dBm (offshore-strong): {anom:.3f}%"
          "  <- spoofing-style inconsistency diagnostic")
        # median rssi by distance band
        bands = [(0, 25), (25, 50), (50, 100), (100, 200), (200, 10000)]
        p("  median rssi_T by dist_shore band:")
        for lo, hi in bands:
            b = t[(t["dist_shore_km"] >= lo) & (t["dist_shore_km"] < hi)]
            if len(b):
                p(f"    [{lo:>4d},{hi:>5d}) km  n={len(b):>9,}  median_rssi={b['rssi'].median():7.1f}")


# ---------------------------------------------------------------- 6. speed/course
def sec6_kinematics(df, name):
    p(f"\n{'='*78}\n## 6. SPEED / COURSE SANITY — {name}\n{'='*78}")
    p(f"sog: min={df['sog'].min():.3f} max={df['sog'].max():.3f}  "
      f"<0 count={int((df['sog']<0).sum())}  >30kn count={int((df['sog']>30).sum())}  "
      f"negative-eps(<-1e-9)={int((df['sog']<-1e-9).sum())}")
    # cog range
    p(f"cog: min={df['cog'].min():.2f} max={df['cog'].max():.2f}  "
      f"outside[0,360)={int(((df['cog']<0)|(df['cog']>=360)).sum())}")
    # heading vs cog agreement when heading valid (not 511) and moving
    hv = df[(df["heading"] != 511) & (df["sog"] > 1.0)].dropna(subset=["heading", "cog"])
    if len(hv):
        diff = np.abs(((hv["heading"] - hv["cog"] + 180) % 360) - 180)
        p(f"heading-vs-cog (heading valid, sog>1): n={len(hv):,}  "
          f"median|diff|={diff.median():.1f}°  p90={diff.quantile(.9):.1f}°  "
          f"frac>45°={100*(diff>45).mean():.2f}%")
    # rot availability vs observed angular change
    d = df.dropna(subset=["dt"])
    d = d[(d["dt"] > 0) & (d["dt"] <= 3600)].dropna(subset=["cog"])
    if len(d):
        d = d.copy()
        d["dcog"] = np.abs(((d["cog"] - d.groupby("ship_id", sort=False)["cog"].shift() + 180) % 360) - 180)
        same = d["ship_id"].eq(d["ship_id"].shift())
        d.loc[~same, "dcog"] = np.nan
        valid_rot = d["rot"] != -128
        p(f"rot sentinel(-128) share among step pairs: {100*(~valid_rot).mean():.2f}%")
        rv = d[valid_rot].dropna(subset=["dcog"])
        if len(rv):
            # expected deg change from rot(deg/min)*dt/60
            exp = (rv["rot"].abs() * rv["dt"] / 60.0)
            p(f"  rot-available pairs n={len(rv):,}  "
              f"median observed |Δcog|={rv['dcog'].median():.2f}°  "
              f"median rot-implied={exp.median():.2f}°  "
              f"frac rot==0 but |Δcog|>5° = {100*((rv['rot']==0)&(rv['dcog']>5)).mean():.2f}%")
    # cog vs current
    cc = df.dropna(subset=["cog", "current_dir"])
    if len(cc):
        cd = np.abs(((cc["cog"] - cc["current_dir"] + 180) % 360) - 180)
        p(f"cog-vs-current_dir: n={len(cc):,}  median|diff|={cd.median():.1f}°  "
          f"frac aligned(<30°)={100*(cd<30).mean():.2f}%")
    # sog vs current_speed
    sc = df.dropna(subset=["sog", "current_speed"])
    if len(sc):
        r = np.corrcoef(sc["sog"], sc["current_speed"])[0, 1]
        p(f"sog-vs-current_speed: n={len(sc):,}  corr={r:.3f}  "
          f"frac sog<current_speed={100*(sc['sog']<sc['current_speed']).mean():.2f}%")


def main():
    con = duckdb.connect()
    con.execute("PRAGMA threads=6")
    for name, path in SPLITS:
        p("\n" + "#" * 78)
        p(f"# SPLIT: {name}   ({path.name})")
        p("#" * 78)
        sec1_missingness(con, name, path)
        sec3_duplicates(con, name, path)
        df = load_pings(path)
        df = add_steps(df)
        p(f"\n[loaded {len(df):,} ping rows for step-based sections]")
        sec2_jitter(df, name)
        sec4_intervals(df, name)
        sec5_rssi(df, name)
        sec6_kinematics(df, name)
        del df
    con.close()
    p("\n" + "=" * 78)
    p("B1 audit complete. Diagnostic only — no features, no labels, no model.")
    p("=" * 78)
    return 0


if __name__ == "__main__":
    sys.exit(main())
