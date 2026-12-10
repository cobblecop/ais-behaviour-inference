#!/usr/bin/env python
"""B3 — Arabian Sea (AS) vs Bay of Bengal (BB) domain-shift audit.

*** LABEL-FREE. This script NEVER opens train_labels.csv or sample_submission.csv. ***

It builds a per-ship DIAGNOSTIC feature table from ping-derived summaries only, then:
  1. compares train (AS) vs unlabelled+test (BB) per feature (quantiles, KS, PSI),
  2. trains a domain-adversarial discriminator (AS=0 / BB=1) with held-out AUC + importances,
  3. emits pruning / relativising recommendations and validation-design inputs.

Sentinel masking (E6), duplicate handling on dedup columns (E7) and no post-track side-table
values (E1) are all respected. The discriminator is DIAGNOSTIC ONLY and is never a model feature.

Run (repo root, pinned env):
  uv run work/scripts/b3_domain_shift.py
"""
import sys
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
SPLITS = {
    "train": REPO / "train_pings.parquet",       # AS
    "unlabelled": REPO / "unlabelled_pings.parquet",  # BB
    "test": REPO / "test_pings.parquet",         # BB
}
R_EARTH_KM = 6371.0088


def p(*a):
    print(*a, flush=True)


def banner(t):
    p("\n" + "=" * 78); p(t); p("=" * 78)


# --------------------------------------------------------------- per-ship features
def per_ship(path):
    """Per-ship label-free feature table. Sentinels masked; dedup counts included."""
    # The lateral join for dt_std is expensive; compute dt stats separately and merge.
    base_q = f"""
    with base as (
      select * ,
        case when heading = 511 then NULL else heading end as heading_v,
        case when rot = -128 then NULL else rot end as rot_v,
        case when nav_status = 15 then NULL else nav_status end as nav_v
      from read_parquet('{path.as_posix()}')
    )
    select ship_id,
      count(*) as n_raw, count(distinct ts) as n_dedup,
      (max(ts)-min(ts))/3600.0 as track_hours,
      avg(sog) as sog_mean, stddev_pop(sog) as sog_std,
      sum(case when sog<0.5 then 1 else 0 end)::double/count(*) as sog_slow_share,
      sum(case when sog>8 then 1 else 0 end)::double/count(*) as sog_fast_share,
      max(sog) as sog_max,
      sum(case when receiver='T' then 1 else 0 end)::double/count(*) as T_share,
      avg(rssi) as rssi_mean, stddev_pop(rssi) as rssi_std,
      avg(wind_speed) as wind_mean, avg(wave_height) as wave_mean,
      avg(current_speed) as cur_mean,
      avg(sin(radians(current_dir))) as cur_dir_sin,
      avg(cos(radians(current_dir))) as cur_dir_cos,
      avg(depth_m) as depth_mean,
      avg(dist_shore_km) as dshore_mean, stddev_pop(dist_shore_km) as dshore_std,
      max(dist_shore_km) as dshore_max,
      avg(is_night) as night_share,
      sum(case when nav_status=15 then 1 else 0 end)::double/count(*) as nav15_share,
      sum(case when heading=511 then 1 else 0 end)::double/count(*) as heading511_share,
      sum(case when rot=-128 then 1 else 0 end)::double/count(*) as rotm128_share,
      avg(draught) as draught_mean, stddev_pop(draught) as draught_std,
      avg(dim_bow+dim_stern) as loa_mean,
      count(distinct firmware) as n_firmware, count(distinct ais_class) as n_ais,
      count(distinct msg_type) as n_msg, count(distinct destination) as n_dest,
      avg(lat) as lat_mean, avg(lon) as lon_mean,
      avg(wind_speed)/NULLIF(avg(current_speed),0) as wind_cur_ratio
    from base group by ship_id
    """
    df = duckdb.connect().execute(base_q).df()
    # dt quantiles per ship via a second pass (median/p90/p99 of consecutive ts diffs)
    dtq = f"""
    with d as (
      select ship_id, ts - lag(ts) over (partition by ship_id order by ts) as dt
      from read_parquet('{path.as_posix()}')
    )
    select ship_id,
      median(dt) as dt_med, quantile_cont(dt, 0.9) as dt_p90, quantile_cont(dt, 0.99) as dt_p99,
      max(dt) as dt_max,
      sum(case when dt > 3600 then 1 else 0 end)::double/count(*) as gap_gt1h,
      sum(case when dt > 21600 then 1 else 0 end)::double/count(*) as gap_gt6h
    from d where dt is not null and dt >= 0 group by ship_id
    """
    dt = duckdb.connect().execute(dtq).df()
    df = df.merge(dt, on="ship_id", how="left")
    return df


# GLOBAL category order (derived once from the full static vessels.csv) so that the integer
# codes mean the same thing in every split. These codes are ARBITRARY LABELS for the
# discriminator/KS table only — they are NOT to be used as numeric features downstream.
_VES = pd.read_csv(REPO / "vessels.csv")
VTYPE_ORDER = sorted(_VES["vessel_type"].dropna().unique().tolist())
FLAG_ORDER = sorted(_VES["flag"].dropna().unique().tolist())
VTYPE_MAP = {v: i for i, v in enumerate(VTYPE_ORDER)}
FLAG_MAP = {f: i for i, f in enumerate(FLAG_ORDER)}


def add_registry(df):
    """Static registry priors (safe unconditional join, no E1 issue for static fields)."""
    v = pd.read_csv(REPO / "vessels.csv")
    df = df.merge(v[["ship_id", "vessel_type", "flag", "length_m", "gross_tonnage",
                     "year_built", "has_imo"]], on="ship_id", how="left")
    # GLOBAL category mapping (identical codes across splits). Arbitrary codes, not numeric
    # features: used only to quantify shift / feed the domain discriminator.
    df["vtype_code"] = df["vessel_type"].map(VTYPE_MAP)
    df["flag_code"] = df["flag"].map(FLAG_MAP)
    return df


# --------------------------------------------------------------- shift statistics
def ks_stat(a, b):
    a = np.sort(a[np.isfinite(a)]); b = np.sort(b[np.isfinite(b)])
    if len(a) == 0 or len(b) == 0:
        return np.nan
    grid = np.concatenate([a, b])
    ca = np.searchsorted(a, grid, side="right") / len(a)
    cb = np.searchsorted(b, grid, side="right") / len(b)
    return float(np.max(np.abs(ca - cb)))


def psi(a, b, bins=10):
    a = a[np.isfinite(a)]; b = b[np.isfinite(b)]
    if len(a) < 10 or len(b) < 10:
        return np.nan
    qs = np.quantile(a, np.linspace(0, 1, bins + 1))
    qs = np.unique(qs)
    if len(qs) < 3:
        return np.nan
    pa, _ = np.histogram(a, bins=qs)
    pb, _ = np.histogram(b, bins=qs)
    pa = pa / max(pa.sum(), 1); pb = pb / max(pb.sum(), 1)
    eps = 1e-6
    pa = np.clip(pa, eps, None); pb = np.clip(pb, eps, None)
    return float(np.sum((pb - pa) * np.log(pb / pa)))


def main():
    banner("B3 — AS vs BB domain-shift audit  (LABEL-FREE)")

    feats = {}
    for name, path in SPLITS.items():
        _df = add_registry(per_ship(path))
        # deterministic row order (duckdb group-by order is not guaranteed)
        feats[name] = _df.sort_values("ship_id", kind="mergesort").reset_index(drop=True)
        p(f"{name:11s}: per-ship rows = {len(feats[name]):,}")

    train = feats["train"]
    bb = pd.concat([feats["unlabelled"], feats["test"]], ignore_index=True)
    p(f"\ntrain (AS) ships = {len(train):,}   BB (unlabelled+test) ships = {len(bb):,}")

    num_cols = ["n_raw", "n_dedup", "track_hours", "sog_mean", "sog_std", "sog_slow_share",
                "sog_fast_share", "sog_max", "T_share", "rssi_mean", "rssi_std", "wind_mean",
                "wave_mean", "cur_mean", "cur_dir_sin", "cur_dir_cos", "depth_mean",
                "dshore_mean", "dshore_std", "dshore_max", "night_share", "nav15_share",
                "heading511_share", "rotm128_share", "draught_mean", "draught_std", "loa_mean",
                "n_firmware", "n_ais", "n_msg", "n_dest", "dt_med", "dt_p90", "dt_p99",
                "dt_max", "gap_gt1h", "gap_gt6h", "lat_mean", "lon_mean", "wind_cur_ratio",
                "length_m", "gross_tonnage", "year_built", "has_imo", "vtype_code", "flag_code"]
    num_cols = [c for c in num_cols if c in train.columns]

    # ------------- 1/2. per-feature shift -------------
    banner("2. PER-FEATURE SHIFT  (AS vs BB)  — KS and PSI")
    rows = []
    for c in num_cols:
        a = train[c].to_numpy(dtype="float64")
        b = bb[c].to_numpy(dtype="float64")
        rows.append(dict(feature=c,
                         AS_mean=np.nanmean(a), BB_mean=np.nanmean(b),
                         AS_med=np.nanmedian(a), BB_med=np.nanmedian(b),
                         ks=ks_stat(a, b), psi=psi(a, b)))
    shift = pd.DataFrame(rows).sort_values("ks", ascending=False)
    p(f"{'feature':18s} {'AS_mean':>12s} {'BB_mean':>12s} {'AS_med':>11s} {'BB_med':>11s} {'KS':>7s} {'PSI':>7s}")
    for _, r in shift.iterrows():
        p(f"{r['feature']:18s} {r['AS_mean']:12.3f} {r['BB_mean']:12.3f} "
          f"{r['AS_med']:11.3f} {r['BB_med']:11.3f} {r['ks']:7.3f} {r['psi']:7.3f}")
    p("\nTop 12 shifted by KS:")
    for _, r in shift.head(12).iterrows():
        p(f"  {r['feature']:18s} KS={r['ks']:.3f}  PSI={r['psi']:.3f}")

    # ------------- 3. adversarial discriminator -------------
    banner("3. DOMAIN DISCRIMINATOR (AS=0 / BB=1)  — DIAGNOSTIC ONLY")
    from sklearn.model_selection import StratifiedKFold
    from sklearn.metrics import roc_auc_score
    import lightgbm as lgb

    LGB_PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=31,
                      random_state=20261210, deterministic=True, force_row_wise=True,
                      n_jobs=6, verbose=-1)

    def cv_auc(Xdf, yv, n_splits=5, seed=20261210):
        """Seeded StratifiedKFold; returns (mean_auc, std_auc, oof_importance_series).

        Plain StratifiedKFold is correct HERE because this is a DOMAIN diagnostic: each row
        is one ship, the target is AS-vs-BB, every ship belongs to exactly one split, and the
        domain target has no group structure across rows. StratifiedGroupKFold is reserved for
        the E2/E3 behaviour models where encounter pairs/components must stay in one fold.
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        aucs, imps = [], []
        for _tr, _va in skf.split(Xdf, yv):
            m = lgb.LGBMClassifier(**LGB_PARAMS)
            m.fit(Xdf.iloc[_tr], yv[_tr])
            aucs.append(roc_auc_score(yv[_va], m.predict_proba(Xdf.iloc[_va])[:, 1]))
            imps.append(m.feature_importances_)
        return float(np.mean(aucs)), float(np.std(aucs)), pd.Series(
            np.mean(imps, axis=0), index=Xdf.columns).sort_values(ascending=False), aucs

    X = pd.concat([train[num_cols], bb[num_cols]], ignore_index=True).astype("float64")
    y = np.r_[np.zeros(len(train)), np.ones(len(bb))]
    auc_m, auc_s, imp, _ = cv_auc(X, y)
    p(f"5-fold adversarial AUC (AS vs BB) = {auc_m:.4f} +/- {auc_s:.4f}   (0.5=indistinguishable)")
    p("\nTop 15 discriminator importances (mean over folds):")
    for f, v in imp.head(15).items():
        p(f"  {f:18s} {v:.2f}")

    # geography-blind adversarial AUC: exclude raw lat/lon (the trivial separator)
    geo_blind = [c for c in num_cols if c not in ("lat_mean", "lon_mean")]
    Xg = pd.concat([train[geo_blind], bb[geo_blind]], ignore_index=True).astype("float64")
    aucg_m, aucg_s, impg, _ = cv_auc(Xg, y)
    p(f"\nGEOGRAPHY-BLIND 5-fold adversarial AUC (raw lat/lon removed) = {aucg_m:.4f} +/- {aucg_s:.4f}")
    p("  top 10 (geography-blind):")
    for f, v in impg.head(10).items():
        p(f"    {f:18s} {v:.2f}")

    # sanity contrast: unlabelled vs test (both BB) should be near chance
    Xb = pd.concat([feats["unlabelled"][num_cols], feats["test"][num_cols]],
                   ignore_index=True).astype("float64")
    yb = np.r_[np.zeros(len(feats["unlabelled"])), np.ones(len(feats["test"]))]
    auc2_m, auc2_s, _, _ = cv_auc(Xb, yb, n_splits=5, seed=20261210)
    p(f"\ncontrast: unlabelled vs test (both BB) 5-fold AUC = {auc2_m:.4f} +/- {auc2_s:.4f}")

    p("\nNOTE: all of this is LABEL-FREE. No label file was read. The discriminator is "
      "DIAGNOSTIC ONLY and must never be used as a feature or for predictions.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
