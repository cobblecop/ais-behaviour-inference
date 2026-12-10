#!/usr/bin/env python
"""B2 — label / registry-type puzzle.

*** DIAGNOSTIC EDA ONLY — THIS IS THE ONE SCRIPT ALLOWED TO READ train_labels.csv. ***

Label use is restricted to DIAGNOSTIC EDA ON TRAINING SHIPS (25,000 ships, AS).
- It computes NO label statistic on unlabelled/test ships (they are never read here).
- It produces NO feature, prior, threshold, pseudo-label or model input.
- It trains NO model.
- Every label-based table is DIAGNOSTIC ONLY and is marked as such in the output/report.

It joins:
  - vessels.csv            (static registry, safe unconditional join)
  - licences.csv           (MID-TRACK DIAGNOSTIC APPROXIMATION: valid_from <= track-midpoint
                            date <= valid_to; NOT the full per-ping E1 rule. B3 must use
                            per-ping valid_from <= ping_date <= valid_to with sector AND gear.)
  - port_calls.csv         (E1 as-of: departure < track_start, no overlap)
  - registry_history.csv   (E1 STRICT UTC: date < date(track_start))

Run (repo root, pinned env):
  uv run work/scripts/b2_label_type_puzzle.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
TRAIN_PINGS = REPO / "train_pings.parquet"
LABELS = REPO / "train_labels.csv"
CONTESTED = ["cargo_transit", "tanker_transit", "trawling", "research_survey"]
GEAR_MAP = {"longline": "longlining", "purse_seine": "purse_seining", "trawl": "trawling"}
R_EARTH_KM = 6371.0088


def p(*a):
    print(*a, flush=True)


def banner(t):
    p("\n" + "=" * 78)
    p(t)
    p("=" * 78)


# ------------------------------------------------------------------ per-ship stats
def per_ship_ping_stats(con):
    """Per-ship aggregation over train pings only. Label-free by construction."""
    q = """
    select ship_id,
      count(*) n_pings,
      avg(sog) sog_mean, stddev_pop(sog) sog_std,
      sum(case when sog<0.5 then 1 else 0 end)::double/count(*) slow_share,
      sum(case when sog>8   then 1 else 0 end)::double/count(*) fast_share,
      avg(draught) draught_mean, stddev_pop(draught) draught_std,
      avg(dim_bow+dim_stern) loa_ping_m,
      max(dim_bow+dim_stern)-min(dim_bow+dim_stern) loa_ping_range,
      avg(rssi) rssi_mean, stddev_pop(rssi) rssi_std,
      sum(case when receiver='T' then 1 else 0 end)::double/count(*) T_share,
      sum(case when is_night=1 then 1 else 0 end)::double/count(*) night_share,
      count(distinct firmware) n_firmware,
      count(distinct ais_class) n_ais,
      count(distinct destination) n_dest,
      count(distinct msg_type) n_msg,
      min(ts) tstart, max(ts) tend,
      avg(wind_speed) wind_mean, avg(wave_height) wave_mean, avg(current_speed) cur_mean,
      avg(dist_shore_km) dshore_mean
    from read_parquet('{p}')
    group by ship_id
    """
    return con.execute(q.format(p=TRAIN_PINGS.as_posix())).df()


def per_ship_track_shape(con):
    """Straightness, turn-angle and survey-regularity stats from per-ship tracks.

    Uses cog (E6: rotation sentinel rot=-128 is not used here; cog is never sentinel).
    Straightness = net displacement / gross path length (1.0 = straight line).
    Turn angle = circular |Δcog| between consecutive pings of a ship.
    Reversal count = # of consecutive |Δcog| > 90 deg pairs (survey-line U-turns).
    """
    df = con.execute(f"""
      select ship_id, ts, lat, lon, cog
      from read_parquet('{TRAIN_PINGS.as_posix()}')
      order by ship_id, ts
    """).df()
    out = []
    for sid, g in df.groupby("ship_id", sort=False):
        lat = g["lat"].to_numpy(); lon = g["lon"].to_numpy()
        cog = g["cog"].to_numpy()
        if len(lat) < 3:
            out.append((sid, np.nan, np.nan, np.nan, 0.0, np.nan)); continue
        # step distances (haversine)
        la1, lo1, la2, lo2 = map(np.radians, [lat[:-1], lon[:-1], lat[1:], lon[1:]])
        a = np.sin((la2-la1)/2)**2 + np.cos(la1)*np.cos(la2)*np.sin((lo2-lo1)/2)**2
        step = 2*R_EARTH_KM*np.arcsin(np.sqrt(np.clip(a, 0, 1)))
        gross = step.sum()
        # net displacement from first to last
        la1n, lo1n, la2n, lo2n = map(np.radians, [lat[0], lon[0], lat[-1], lon[-1]])
        aa = np.sin((la2n-la1n)/2)**2 + np.cos(la1n)*np.cos(la2n)*np.sin((lo2n-lo1n)/2)**2
        net = 2*R_EARTH_KM*np.arcsin(np.sqrt(np.clip(aa, 0, 1)))
        straight = net/gross if gross > 0 else np.nan
        # turn angles
        d = np.abs(((np.diff(cog) + 180) % 360) - 180)
        turn_med = np.median(d) if len(d) else np.nan
        turn_p90 = np.percentile(d, 90) if len(d) else np.nan
        reversals = int((d > 90).sum())
        # reversal rate per 100 pings
        rev_rate = 100.0*reversals/max(len(d), 1)
        out.append((sid, straight, turn_med, turn_p90, rev_rate, gross))
    return pd.DataFrame(out, columns=["ship_id", "straightness", "turn_med_deg",
                                      "turn_p90_deg", "reversal_per100", "gross_km"])


# ------------------------------------------------------------------ E1 as-of joins
def licences_asof(ship_stats):
    """Licence presence at the ship's track, plus gear (mapped) and type match.

    E1: valid_from <= ping_date <= valid_to at each ping. For a per-ship diagnostic we use
    the track midpoint date as the reference ping date (the licence must be valid mid-track).
    Absence is 'no licence'; we never coerce absence into a negative label.
    """
    lic = pd.read_csv(REPO / "licences.csv")
    lic["valid_from"] = pd.to_datetime(lic["valid_from"], utc=True)
    lic["valid_to"] = pd.to_datetime(lic["valid_to"], utc=True)
    lic["gear_label"] = lic["gear"].map(GEAR_MAP)
    mid = pd.to_datetime((ship_stats["tstart"] + ship_stats["tend"]) // 2, unit="s", utc=True)
    ref = pd.DataFrame({"ship_id": ship_stats["ship_id"], "ref_date": mid})
    j = ref.merge(lic, on="ship_id", how="left")
    j["in_window"] = (j["valid_from"] <= j["ref_date"]) & (j["ref_date"] <= j["valid_to"])
    valid = j[j["in_window"] == True]  # noqa: E712
    agg = valid.groupby("ship_id").agg(
        n_lic=("sector_id", "size"),
        gears=("gear_label", lambda s: ",".join(sorted(set(s.dropna())))),
    ).reset_index()
    # any licence at all (whether in window) for the "licensed ever" flag
    ever = j[j["valid_from"].notna()].groupby("ship_id").size().rename("n_lic_ever").reset_index()
    out = ref[["ship_id"]].merge(agg, on="ship_id", how="left").merge(ever, on="ship_id", how="left")
    out["n_lic"] = out["n_lic"].fillna(0).astype(int)
    out["n_lic_ever"] = out["n_lic_ever"].fillna(0).astype(int)
    out["licensed_asof"] = out["n_lic"] > 0
    out["gears"] = out["gears"].fillna("")
    return out[["ship_id", "n_lic", "n_lic_ever", "licensed_asof", "gears"]]


def registry_asof(ship_stats):
    """Registry change counts as-of strict UTC track start (E1)."""
    h = pd.read_csv(REPO / "registry_history.csv")
    h["date"] = pd.to_datetime(h["date"], utc=True)
    ref = pd.DataFrame({
        "ship_id": ship_stats["ship_id"],
        "tstart_day": pd.to_datetime(ship_stats["tstart"], unit="s", utc=True).dt.normalize(),
    })
    j = ref.merge(h, on="ship_id", how="left")
    pre = j[j["date"] < j["tstart_day"]]
    n_flag = pre[pre["field"] == "flag"].groupby("ship_id").size().rename("n_flag_pre")
    n_name = pre[pre["field"] == "name"].groupby("ship_id").size().rename("n_name_pre")
    out = ref[["ship_id"]].merge(n_flag, on="ship_id", how="left").merge(n_name, on="ship_id", how="left")
    return out.fillna({"n_flag_pre": 0, "n_name_pre": 0})


def port_calls_asof(ship_stats):
    """Count of port calls completed strictly before the track started (E1)."""
    pc = pd.read_csv(REPO / "port_calls.csv")
    pc["departure"] = pd.to_datetime(pc["departure"], utc=True)
    ref = pd.DataFrame({
        "ship_id": ship_stats["ship_id"],
        "tstart_utc": pd.to_datetime(ship_stats["tstart"], unit="s", utc=True),
    })
    j = ref.merge(pc, on="ship_id", how="left")
    pre = j[j["departure"] < j["tstart_utc"]]
    n = pre.groupby("ship_id").size().rename("n_calls_pre")
    return ref[["ship_id"]].merge(n, on="ship_id", how="left").fillna({"n_calls_pre": 0})


# ------------------------------------------------------------------ analysis helpers
def mutual_info(a, b):
    """Mutual information (nats) between two categorical Series over their intersection."""
    df = pd.DataFrame({"a": a, "b": b}).dropna()
    if len(df) == 0:
        return np.nan
    pa = df["a"].value_counts(normalize=True)
    pb = df["b"].value_counts(normalize=True)
    pab = df.groupby(["a", "b"]).size() / len(df)
    mi = 0.0
    for (av, bv), pxy in pab.items():
        mi += pxy * np.log(pxy / (pa[av] * pb[bv]))
    return mi


def sep_ratio(x, y):
    """Between-group separation: |mean difference| / pooled std (Cohen's d style).

    Returns an ABSOLUTE value (|d|), so any reported "+" sign denotes magnitude, not
    direction of the effect.
    """
    x = pd.Series(x).dropna(); y = pd.Series(y).dropna()
    if len(x) < 3 or len(y) < 3:
        return np.nan
    sp = np.sqrt((x.var(ddof=1) + y.var(ddof=1)) / 2)
    return abs(x.mean() - y.mean()) / sp if sp > 0 else np.nan


def main():
    con = duckdb.connect(); con.execute("PRAGMA threads=6")
    banner("B2 — label / registry-type puzzle  (DIAGNOSTIC EDA; labels = train ships only)")

    lab = pd.read_csv(LABELS)
    p(f"train_labels.csv: {len(lab)} ships, {lab.label.nunique()} classes")

    stats = per_ship_ping_stats(con)
    shape = per_ship_track_shape(con)
    stats = stats.merge(shape, on="ship_id", how="left")
    lic = licences_asof(stats)
    reg = registry_asof(stats)
    calls = port_calls_asof(stats)
    ves = pd.read_csv(REPO / "vessels.csv")

    df = (stats
          .merge(ves, on="ship_id", how="left")
          .merge(lic, on="ship_id", how="left")
          .merge(reg, on="ship_id", how="left")
          .merge(calls, on="ship_id", how="left")
          .merge(lab, on="ship_id", how="inner"))   # inner: only labelled train ships
    p(f"merged diagnostic frame: {len(df)} rows, {df.shape[1]} cols")

    contested = df[df["label"].isin(CONTESTED)].copy()
    p(f"contested-class ships: {len(contested)}")

    # ------------- 1. label x registry_type crosstab + MI -------------
    banner("1. LABEL x REGISTRY_TYPE crosstab (DIAGNOSTIC ONLY)")
    ct = pd.crosstab(contested["label"], contested["vessel_type"])
    p(ct.to_string())
    mi_all = mutual_info(contested["label"], contested["vessel_type"])
    p(f"\nMutual information label~vessel_type over contested classes: {mi_all:.4f} nats")

    # ------------- 2. physical-evidence crosstab by (label, type) -------------
    banner("2. PHYSICAL EVIDENCE by (label, registry_type)  (DIAGNOSTIC ONLY)")
    metrics = ["draught_mean", "loa_ping_m", "gross_tonnage", "length_m",
               "sog_mean", "slow_share", "straightness", "reversal_per100"]
    for lab_c in CONTESTED:
        p(f"\n--- {lab_c} ---")
        sub = contested[contested["label"] == lab_c]
        types = sub["vessel_type"].value_counts().index[:3]
        p(f"{'registry_type':12s} {'n':>5s} " + " ".join(f"{m[:11]:>11s}" for m in metrics))
        for vt in types:
            s = sub[sub["vessel_type"] == vt]
            row = [f"{s[m].mean():11.3f}" if m in s else f"{'-':>11s}" for m in metrics]
            p(f"{vt:12s} {len(s):5d} " + " ".join(row))

    # ------------- 3. which field does physics align with? -------------
    banner("3. DOES PHYSICS ALIGN WITH LABEL OR REGISTRY TYPE?  (DIAGNOSTIC ONLY)")
    # Compare the (label,type) cells for the key confusable pairs using size/draught.
    p("Key confusable pairs (registry_type vs label role):")
    pairs = [
        ("cargo_transit", "tanker"), ("cargo_transit", "cargo"),
        ("tanker_transit", "cargo"), ("tanker_transit", "tanker"),
        ("trawling", "research"), ("trawling", "fishing"),
        ("research_survey", "fishing"), ("research_survey", "research"),
    ]
    p(f"{'label':18s} {'registry':10s} {'n':>5s} {'draught':>8s} {'LOA_ping':>9s} {'reg_len':>8s} {'sog':>6s}")
    for lc, vt in pairs:
        s = contested[(contested["label"] == lc) & (contested["vessel_type"] == vt)]
        if len(s) == 0:
            continue
        p(f"{lc:18s} {vt:10s} {len(s):5d} {s['draught_mean'].mean():8.2f} "
          f"{s['loa_ping_m'].mean():9.1f} {s['length_m'].mean():8.1f} {s['sog_mean'].mean():6.2f}")

    # Cohen's d: draught within label split by registry type (tanker vs cargo role)
    banner("3b. separation ratios (Cohen's d) — which field does the evidence track?")
    def d_for(metric, lc, types):
        a = contested[(contested["label"] == lc) & (contested["vessel_type"] == types[0])][metric]
        b = contested[(contested["label"] == lc) & (contested["vessel_type"] == types[1])][metric]
        return sep_ratio(a, b)
    for lc, types in [("cargo_transit", ("tanker", "cargo")),
                      ("tanker_transit", ("cargo", "tanker")),
                      ("trawling", ("research", "fishing")),
                      ("research_survey", ("fishing", "research"))]:
        p(f"\n{lc}: {types[0]} vs {types[1]}")
        for m in ["draught_mean", "loa_ping_m", "gross_tonnage", "length_m", "sog_mean",
                  "slow_share", "straightness", "reversal_per100"]:
            p(f"   {m:18s} d = {d_for(m, lc, types):+.3f}")

    # ------------- 4. hypothesis tests -------------
    banner("4. HYPOTHESIS TESTS  (DIAGNOSTIC ONLY)")

    # H1: research-vs-fishing split inside trawling/research_survey is licence-driven
    p("\nH1: is the research-vs-fishing split inside trawling / research_survey driven by LICENCE?")
    for lc in ["trawling", "research_survey"]:
        sub = contested[contested["label"] == lc]
        for vt in ["research", "fishing"]:
            s = sub[sub["vessel_type"] == vt]
            if len(s) == 0:
                continue
            p(f"  {lc} / registry={vt:8s}: n={len(s):4d}  licensed_asof={s['licensed_asof'].mean():.3f}  "
              f"n_lic_mean={s['n_lic'].mean():.2f}  gears={s['gears'].value_counts().head(2).to_dict()}")
    # also: does licence predict label within a registry type?
    p("\n  Within registry_type=fishing: licence rate by label")
    fis = contested[contested["vessel_type"] == "fishing"]
    p("  " + fis.groupby("label")["licensed_asof"].agg(["size", "mean"]).to_string().replace("\n", "\n  "))

    # H2: cargo-vs-tanker split inside transit labels is hull-size/draught driven
    p("\nH2: is the cargo-vs-tanker split inside cargo_transit / tanker_transit hull-size driven?")
    for lc in ["cargo_transit", "tanker_transit"]:
        sub = contested[contested["label"] == lc]
        p(f"  {lc}: draught_mean by registry_type")
        p("   " + sub.groupby("vessel_type")["draught_mean"].agg(["size", "mean", "std"]).to_string().replace("\n", "\n   "))

    # ------------- 5. bimodality within each label -------------
    banner("5. BIMODALITY within each contested label  (DIAGNOSTIC ONLY)")
    p(f"{'label':18s} {'metric':12s} {'n':>5s} {'mean':>8s} {'std':>8s} {'min':>8s} {'max':>8s} {'skew':>7s}")
    for lc in CONTESTED:
        s = contested[contested["label"] == lc]
        for m in ["draught_mean", "loa_ping_m", "sog_mean"]:
            x = s[m].dropna()
            if len(x) < 3:
                continue
            p(f"{lc:18s} {m:12s} {len(x):5d} {x.mean():8.2f} {x.std():8.2f} "
              f"{x.min():8.2f} {x.max():8.2f} {x.skew():7.2f}")

    # ------------- 6. misdeclaration candidates -------------
    banner("6. MISDECLARATION CANDIDATES  (DIAGNOSTIC ONLY)")
    # LOA mismatch: ping-derived LOA vs registry length
    contested["loa_mismatch_m"] = (contested["loa_ping_m"] - contested["length_m"]).abs()
    p("LOA mismatch |ping_LOA - registry_length| by (label, type):")
    g = contested.groupby(["label", "vessel_type"])["loa_mismatch_m"].agg(["size", "mean"]).reset_index()
    p(g.sort_values("mean", ascending=False).head(12).to_string(index=False))

    # ------------- 7. summary metrics for report -------------
    banner("7. SUMMARY NUMBERS  (for report; all DIAGNOSTIC ONLY)")
    p(f"contested ships: {len(contested)} / {len(df)} labelled train ships")
    p(f"crosstab MI (label ~ vessel_type): {mi_all:.4f} nats")
    for lc in CONTESTED:
        s = contested[contested["label"] == lc]
        # sort by count desc then name for deterministic output across runs
        _vc = s["vessel_type"].value_counts()
        _d = {k: int(_vc[k]) for k in sorted(_vc.index, key=lambda k: (-_vc[k], k))}
        p(f"  {lc:18s} n={len(s):4d}  types={_d}")

    p("\nNOTE: every label-derived value above is DIAGNOSTIC ONLY and is never used as a "
      "feature, prior, threshold or pseudo-label.")

    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
