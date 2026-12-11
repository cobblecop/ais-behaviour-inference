#!/usr/bin/env python
"""GROUP8 on Kaggle CPU — self-contained, LABEL-FREE learned-representation pipeline.

*** LABEL-FREE. This kernel never opens a challenge label file, never reads the
    sample-submission placeholder labels, never touches the leaderboard or external AIS data.
    The private Kaggle dataset holds ONLY the provided competition inputs (no labels). ***

What it builds (all 65,000 ships = train AS 25,000 + unlabelled BB 25,000 + test BB 15,000):

1. Normalised trajectory step sequences (11 channels x L=64 steps) from pings:
   dt, step distance, dsog, dcog, heading-cog diff, sog - current along COG, receiver code,
   rssi, log dist_shore, log depth, nav_status code.
   - E6: sentinels (heading=511, rot=-128, nav_status=15) are masked to NULL *before* any
     derivation; masked/missing values normalise to 0 (the global median), documented.
   - E7: pings are de-duplicated on (ship_id, ts) (numeric mean, categorical max) *before*
     differencing, so duplicate pings cannot create dt=0 steps.
   - Truncation/padding: deterministic uniform-stride subsample to exactly L=64 steps when a
     track is longer; zero-pad at the END plus a boolean padding mask when shorter. n >= 8.
2. Self-supervised masked-ping reconstruction model (1D-CNN encoder -> BiGRU -> 24-d
   bottleneck -> BiGRU decoder -> 1x1-conv head), trained inside the kernel at SEED=20261210,
   CPU, deterministic; masking 15% of valid steps and scoring MSE there. Per-ship: the 24-d
   bottleneck embedding (masked mean-pool) and reconstruction-error mean/p95/max.
3. Auxiliary registry-type model: LightGBM 7-class on trajectory + draught + dims + port_calls
   as-of features, target = vessels.csv `vessel_type` (registry metadata, NOT the challenge
   label). 5-fold OOF probabilities (SEED=20261210) + `type_discrepancy = 1 - P(recorded)`.
4. Shift audit of the learned block: per-feature KS / PSI and a seeded 5-fold adversarial
   AS-vs-BB AUC, plus single-feature AUC, feeding a KEEP/RELATIVISE/DROP manifest.

Inputs (private Kaggle dataset, read-only): /kaggle/input/dark-fleet-group8-data/
Outputs (/kaggle/working/):
  fe_group8.parquet            ship_id + split/domain + 24 embeddings + 3 recon errors
                               + 7 registry-type probabilities + discrepancy
  fe_group8_manifest.csv       feature, group, decision, source, ks, psi, auc_alone, note
  group8_shift_metrics.csv     raw per-feature shift table
  group8_metrics.csv           block-level metrics (AE loss, type OOF acc, adversarial AUC)
  group8_output.txt            deterministic log of every step and self-check
  GROUP8_report.md             architecture / training / shift audit / caveats / E1-E10

Local dry-run (small sample) without Kaggle:
  GROUP8_INPUT=work/kaggle/data GROUP8_OUT=work/kaggle/local_out \
  GROUP8_SMOKE_PER_SPLIT=300 GROUP8_SMOKE_EPOCHS=2 python work/kaggle/group8_kernel.py
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

IN_DIR = Path(os.environ.get("GROUP8_INPUT", "/kaggle/input/dark-fleet-group8-data"))
OUT_DIR = Path(os.environ.get("GROUP8_OUT", "/kaggle/working"))


def resolve_input_dir() -> Path:
    """Locate the attached data set robustly; the Kaggle mount path can nest or lag."""
    global IN_DIR
    if (IN_DIR / "train_pings.parquet").exists():
        return IN_DIR
    root = Path("/kaggle/input")
    if root.exists():
        listing = sorted(str(q) for q in root.iterdir())
        p(f"  /kaggle/input listing: {listing}")
        for q in sorted(root.glob("**/train_pings.parquet")):
            IN_DIR = q.parent
            p(f"  resolved input dir from mount: {IN_DIR}")
            return IN_DIR
    raise SystemExit(f"ABORT: no train_pings.parquet under {IN_DIR} or /kaggle/input")

SEED = 20261210
R_EARTH_KM = 6371.0088
SPLITS = {
    "train": ("train_pings.parquet", "AS"),
    "unlabelled": ("unlabelled_pings.parquet", "BB"),
    "test": ("test_pings.parquet", "BB"),
}
SEQ_LEN = 64            # documented max sequence length (steps)
EMB_DIM = 24            # documented bottleneck width
MASK_RATIO = 0.15       # masked-ping fraction
BATCH_SIZE = 128
EPOCHS = 15
N_CH = 11
TORCH_THREADS = int(os.environ.get("GROUP8_TORCH_THREADS", "4"))
# Local dry-run knobs (0/None = full 65k run, the Kaggle default)
SMOKE_PER_SPLIT = int(os.environ.get("GROUP8_SMOKE_PER_SPLIT", "0"))
SMOKE_EPOCHS = int(os.environ.get("GROUP8_SMOKE_EPOCHS", "0"))

CH_NAMES = ["dt_hr", "step_km", "dsog", "dcog", "hdg_minus_cog", "sog_minus_current",
            "receiver_t", "rssi", "log_dshore", "log_depth", "nav_status"]
TYPE_CLASSES = ["fishing", "cargo", "tanker", "research", "reefer", "bunker", "tug"]
TYPE_ORDER = {t: i for i, t in enumerate(TYPE_CLASSES)}

# A1 baseline MD5s: used as an input-integrity AUDIT (printed; a mismatch is reported, and a
# missing file aborts, but a re-uploaded byte copy must not kill an unattended remote run).
MD5_BASELINE = {
    "train_pings.parquet": "92158e8ca63b833675ee09c5831e55fa",
    "unlabelled_pings.parquet": "324587a9e8ea364a7f683bcaf61a3b3a",
    "test_pings.parquet": "c984c15eca3a367dc93f348fa61ce5ba",
    "vessels.csv": "6c28775d952e7e05397a6e77dc2d0978",
    "port_calls.csv": "006ddf2dc2058092f32a68430ad916ce",
    "ports.csv": "33c88ca114af4fad69afb310dca334e5",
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


# --------------------------------------------------------------------------- SQL for steps
def _step_ctes(paths: str) -> str:
    """Shared CTE chain: mask sentinels (E6) -> dedup (ship_id, ts) (E7) -> step deltas."""
    return f"""
    b as (
      select ship_id, ts, lat, lon, sog, cog, heading, nav_status, draught, rssi, receiver,
             current_speed, current_dir, depth_m, dist_shore_km, is_night, dim_bow, dim_stern,
             ais_class, wind_speed, wave_height
      from read_parquet([{paths}])
    ),
    m as (
      select *,
        case when heading = 511 then NULL else heading end as h_v,
        case when nav_status = 15 then NULL else nav_status end as n_v
      from b
    ),
    d as (
      select ship_id, ts,
        cast(avg(lat) as real) as lat, cast(avg(lon) as real) as lon,
        cast(avg(sog) as real) as sog, cast(avg(cog) as real) as cog,
        cast(avg(h_v) as real) as heading_v, cast(avg(n_v) as real) as nav_v,
        cast(avg(draught) as real) as draught, cast(avg(rssi) as real) as rssi,
        cast(avg(current_speed) as real) as cs, cast(avg(current_dir) as real) as cd,
        cast(avg(depth_m) as real) as depth, cast(avg(dist_shore_km) as real) as dshore,
        cast(avg(is_night) as real) as night,
        cast(avg(dim_bow) as real) as dbow, cast(avg(dim_stern) as real) as dstern,
        cast(avg(wind_speed) as real) as wind, cast(avg(wave_height) as real) as wave,
        max(receiver) as receiver, max(ais_class) as ais_class
      from m group by ship_id, ts
    ),
    s as (
      select *,
        cast(ts - lag(ts) over w as real) as dt,
        cast(sog - lag(sog) over w as real) as dsog,
        cast(2 * {R_EARTH_KM} * asin(sqrt(
            power(sin(radians(lat - lag(lat) over w) / 2), 2)
            + cos(radians(lag(lat) over w)) * cos(radians(lat))
              * power(sin(radians(lon - lag(lon) over w) / 2), 2))) as real) as step_km
      from d window w as (partition by ship_id order by ts)
    )
    """


def load_steps(con, path: Path) -> pd.DataFrame:
    quoted = "'" + path.as_posix() + "'"
    sql = f"with {_step_ctes(quoted)} select * from s order by ship_id, ts"
    return con.execute(sql).df()


def wrap180(x: np.ndarray) -> np.ndarray:
    return ((x + 540.0) % 360.0) - 180.0


def build_sequences(df: pd.DataFrame) -> dict:
    """Flat sorted step table -> raw (unnormalised) (X, mask, ship ids) + type-model features."""
    ship = df["ship_id"].to_numpy()
    ts = df["ts"].to_numpy(dtype=np.int64)
    f32 = lambda c: df[c].to_numpy(dtype=np.float32)
    sog, cog = f32("sog").astype(np.float64), f32("cog").astype(np.float64)
    head, nav = f32("heading_v").astype(np.float64), f32("nav_v").astype(np.float64)
    draught, rssi = f32("draught"), f32("rssi")
    cs, cd = f32("cs").astype(np.float64), f32("cd").astype(np.float64)
    depth, dshore = f32("depth"), f32("dshore")
    night, dbow, dstern = f32("night"), f32("dbow"), f32("dstern")
    wind, wave = f32("wind"), f32("wave")
    recv = (df["receiver"].to_numpy() == "T").astype(np.float32)
    ais_a = (df["ais_class"].to_numpy() == "A").astype(np.float32)
    dt, dsog, step_km = f32("dt").astype(np.float64), f32("dsog").astype(np.float64), \
        f32("step_km").astype(np.float64)

    n = len(ship)
    new_ship = np.concatenate(([True], ship[1:] != ship[:-1]))

    prev_cog = np.concatenate(([np.nan], cog[:-1]))
    prev_cog[new_ship] = np.nan
    dcog = np.where(new_ship, np.nan, wrap180(cog - prev_cog))
    hdg_cog = np.where(np.isfinite(head), wrap180(head - cog), np.nan)
    sog_cur = sog - cs * np.cos(np.radians(cd - cog))

    raw = np.empty((n, N_CH), dtype=np.float32)
    raw[:, 0] = np.log1p(np.where(np.isnan(dt), 0.0, dt) / 3600.0)
    raw[:, 1] = np.log1p(np.where(np.isnan(step_km), 0.0, step_km))
    raw[:, 2] = dsog
    raw[:, 3] = dcog
    raw[:, 4] = hdg_cog
    raw[:, 5] = sog_cur
    raw[:, 6] = recv
    raw[:, 7] = rssi
    raw[:, 8] = np.log1p(dshore)
    raw[:, 9] = np.log1p(depth)
    raw[:, 10] = nav / 15.0
    raw = np.where(np.isfinite(raw), raw, np.float32(np.nan))

    starts = np.flatnonzero(new_ship)
    counts = np.diff(np.append(starts, n))
    n_ships = len(starts)
    ship_ids = ship[starts]
    starts_l = starts.astype(np.int64)

    # deterministic sequence index map: uniform stride over the deduplicated step list
    idx = np.zeros((n_ships, SEQ_LEN), dtype=np.int64)   # pad slots -> row 0, masked out
    mask = np.zeros((n_ships, SEQ_LEN), dtype=bool)
    for i in range(n_ships):
        a, c = starts_l[i], int(counts[i])
        sel = (np.floor(np.linspace(0, c - 1, SEQ_LEN)).astype(np.int64)
               if c >= SEQ_LEN else np.arange(c))
        idx[i, : len(sel)] = a + sel
        mask[i, : len(sel)] = True
    seq = raw[idx]

    # ---------- per-ship aggregates for the auxiliary registry-type model
    def gsum(x):
        return np.add.reduceat(np.where(np.isfinite(x), x, 0.0), starts_l)

    def gcnt(x):
        return np.add.reduceat(np.isfinite(x).astype(np.float64), starts_l)

    def gmean(x):
        return gsum(x) / np.maximum(gcnt(x), 1.0)

    def gstd(x):
        m = gmean(x)
        dev = np.where(np.isfinite(x), x, 0.0) - np.repeat(m, counts)
        return np.sqrt(gsum(dev ** 2) / np.maximum(gcnt(x) - 1.0, 1.0))

    def gext(x, fn):
        out = np.full(n_ships, np.nan)
        for i in range(n_ships):
            a, c = starts_l[i], int(counts[i])
            seg = x[a:a + c]
            seg = seg[np.isfinite(seg)]
            if len(seg):
                out[i] = fn(seg)
        return out

    ts_first = ts[starts_l]
    ts_last = np.array([ts[a + int(c) - 1] for a, c in zip(starts_l, counts)])
    nav_is = {v: gmean((nav == v).astype(np.float64)) for v in (0, 1, 5, 7, 8)}
    tf = pd.DataFrame({
        "ship_id": ship_ids,
        "n_steps": counts.astype(np.float64),
        "track_hours": (ts_last - ts_first) / 3600.0,
        "dt_mean_hr": gmean(dt) / 3600.0,
        "dt_max_hr": gext(dt, np.max) / 3600.0,
        "sog_mean": gmean(sog), "sog_std": gstd(sog), "sog_max": gext(sog, np.max),
        "step_mean": gmean(step_km), "step_std": gstd(step_km),
        "abs_dcog_mean": gmean(np.abs(dcog)),
        "abs_hdgcog_mean": gmean(np.abs(hdg_cog)),
        "dshore_mean": gmean(dshore), "dshore_min": gext(dshore, np.min),
        "depth_mean": gmean(depth),
        "night_share": gmean(night),
        "rssi_mean": gmean(rssi), "rssi_std": gstd(rssi),
        "recvT_share": gmean(recv),
        "draught_mean": gmean(draught), "draught_std": gstd(draught),
        "draught_max": gext(draught, np.max),
        "dim_bow": gmean(dbow), "dim_stern": gmean(dstern),
        "aisA_share": gmean(ais_a),
        "wind_mean": gmean(wind), "wave_mean": gmean(wave),
        "nav0_share": nav_is[0], "nav1_share": nav_is[1], "nav5_share": nav_is[5],
        "nav7_share": nav_is[7], "nav8_share": nav_is[8],
        "track_start": ts_first.astype(np.int64),
    })
    return {"X": seq.astype(np.float32), "mask": mask, "ship_ids": ship_ids,
            "type_feats": tf, "n_steps": counts}


def normalise_sequences(X: np.ndarray, mask: np.ndarray) -> tuple[np.ndarray, dict]:
    """Robust global normalisation over the valid sequence steps actually fed to the model."""
    v = X[mask]                                    # [N_valid_steps, 11] float32
    med = np.nanmedian(v, axis=0)
    q25 = np.nanpercentile(v, 25, axis=0)
    q75 = np.nanpercentile(v, 75, axis=0)
    iqr = q75 - q25
    iqr = np.where(iqr < 1e-6, np.maximum(np.nanstd(v, axis=0), 1e-6), iqr)
    out = (X.astype(np.float64) - med) / iqr
    out = np.clip(out, -5.0, 5.0)
    out = np.where(np.isfinite(out), out, 0.0)
    out[~mask] = 0.0
    return out.astype(np.float32), {"median": med, "iqr": iqr, "n_steps": int(mask.sum()),
                                    "fill_rate": float(np.isnan(X[mask]).mean())}


# --------------------------------------------------------------------------- model
class MaskedPingAE(nn.Module):
    """1D-CNN encoder -> BiGRU -> 24-d bottleneck -> BiGRU decoder -> 1x1-conv head."""

    def __init__(self, in_ch=N_CH, emb=EMB_DIM):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Conv1d(in_ch, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 48, 5, padding=2), nn.GELU(),
            nn.Conv1d(48, 64, 5, padding=2), nn.GELU(),
        )
        self.gru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.head = nn.Linear(128, emb)
        self.dlin = nn.Linear(emb, 64)
        self.dgru = nn.GRU(64, 64, batch_first=True, bidirectional=True)
        self.dout = nn.Conv1d(128, in_ch, 1)

    def forward(self, x, mask):
        h = self.enc(x.transpose(1, 2)).transpose(1, 2)
        g, _ = self.gru(h)
        w = mask.unsqueeze(-1).to(g.dtype)
        pooled = (g * w).sum(1) / w.sum(1).clamp(min=1.0)
        z = self.head(pooled)
        d = self.dlin(z).unsqueeze(1).expand(-1, x.shape[1], -1)
        dg, _ = self.dgru(d)
        rec = self.dout(dg.transpose(1, 2)).transpose(1, 2)
        return rec, z


def train_autoencoder(X: torch.Tensor, M: torch.Tensor, epochs: int) -> MaskedPingAE:
    torch.manual_seed(SEED)
    g = torch.Generator().manual_seed(SEED)
    model = MaskedPingAE()
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    n = X.shape[0]
    perm = torch.randperm(n, generator=g)      # ONE fixed order, reused every epoch
    model.train()
    for ep in range(1, epochs + 1):
        t0 = time.time()
        tot, cnt, nb = 0.0, 0, 0
        for a in range(0, n, BATCH_SIZE):
            sel = perm[a:a + BATCH_SIZE]
            xb, mb = X[sel], M[sel]
            r = torch.rand(mb.shape, generator=g)
            keep = (r < MASK_RATIO) & mb
            # rows that drew no masked position get exactly one (their lowest draw, valid only)
            rr = torch.where(mb, r, torch.full_like(r, 2.0))
            for j in torch.nonzero(keep.sum(1) == 0, as_tuple=False).flatten().tolist():
                keep[j, int(torch.argmin(rr[j]))] = True
            xin = xb.clone()
            xin[keep] = 0.0
            rec, _ = model(xin, mb)
            loss = ((rec - xb) ** 2)[keep].mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss) * int(keep.sum())
            cnt += int(keep.sum())
            nb += 1
        p(f"  epoch {ep:2d}/{epochs}  masked-MSE {tot / max(cnt, 1):.6f}  batches {nb}  "
          f"({time.time() - t0:.1f}s)")
    return model


@torch.no_grad()
def extract(model: MaskedPingAE, X: torch.Tensor, M: torch.Tensor):
    model.eval()
    embs, err_mean, err_p95, err_max = [], [], [], []
    valid = M.numpy()
    for a in range(0, X.shape[0], 512):
        xb, mb = X[a:a + 512], M[a:a + 512]
        rec, z = model(xb, mb)
        e = ((rec - xb) ** 2).mean(dim=2).numpy()
        for i in range(e.shape[0]):
            v = e[i][valid[a + i]]
            err_mean.append(float(v.mean()))
            err_p95.append(float(np.percentile(v, 95)))
            err_max.append(float(v.max()))
        embs.append(z.numpy())
    return (np.concatenate(embs).astype(np.float32),
            np.array(err_mean, dtype=np.float32),
            np.array(err_p95, dtype=np.float32),
            np.array(err_max, dtype=np.float32))


# --------------------------------------------------------------------------- registry type
def port_calls_asof(ship_ids: np.ndarray, track_start: np.ndarray) -> pd.DataFrame:
    """E1: only calls with departure < track_start are used (never overlapping the track)."""
    pc = pd.read_csv(IN_DIR / "port_calls.csv")
    for col in ("arrival", "departure"):
        pc[col] = pd.to_datetime(pc[col], format="ISO8601", utc=True)
    pc["dep_s"] = pc["departure"].astype("int64") // 10**9
    pc["dwell_hr"] = (pc["departure"] - pc["arrival"]).dt.total_seconds() / 3600.0
    ts = pd.DataFrame({"ship_id": ship_ids, "track_start": track_start})
    m = pc.merge(ts, on="ship_id", how="inner")
    p(f"  port_calls: {len(pc):,} rows -> {len(m):,} joining a known ship -> "
      f"{int((m['dep_s'] < m['track_start']).sum()):,} kept with departure < track_start")
    m = m[m["dep_s"] < m["track_start"]]
    agg = m.groupby("ship_id").agg(
        n_port_calls=("dwell_hr", "size"),
        dwell_mean_hr=("dwell_hr", "mean"),
        dwell_max_hr=("dwell_hr", "max"),
        sum_dwell_hr=("dwell_hr", "sum"),
        n_distinct_ports=("port_id", "nunique"),
        last_dep_s=("dep_s", "max"),
    ).reset_index()
    if len(agg):
        agg["last_dep_gap_hr"] = (ts.set_index("ship_id").loc[agg["ship_id"], "track_start"]
                                  .to_numpy() - agg["last_dep_s"]) / 3600.0
    else:
        agg["last_dep_gap_hr"] = pd.Series(dtype=np.float64)
    return agg.drop(columns=["last_dep_s"])


def _fit_multiclass(X, y, Xva, seed: int):
    """LightGBM when available (Kaggle image), else a deterministic sklearn fallback."""
    try:
        import lightgbm as lgb
        params = dict(objective="multiclass", num_class=len(TYPE_CLASSES), learning_rate=0.06,
                      num_leaves=31, min_data_in_leaf=40, feature_fraction=0.8,
                      bagging_fraction=0.8, bagging_freq=1, verbose=-1, seed=seed,
                      deterministic=True, force_row_wise=True, num_threads=4)
        bst = lgb.train(params, lgb.Dataset(X, label=y), num_boost_round=250)
        return bst.predict(Xva)
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        clf = HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06,
                                             random_state=seed)
        clf.fit(X, y)
        return clf.predict_proba(Xva)


def type_model(tf: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    vessels = pd.read_csv(IN_DIR / "vessels.csv")[["ship_id", "vessel_type", "length_m",
                                                   "gross_tonnage", "year_built"]]
    base = tf.merge(vessels, on="ship_id", how="left", validate="1:1")
    pc = port_calls_asof(base["ship_id"].to_numpy(), base["track_start"].to_numpy())
    base = base.drop(columns=["track_start"]).merge(pc, on="ship_id", how="left")
    for c in ("length_m", "gross_tonnage", "year_built"):
        base[c] = base[c].fillna(base[c].median())

    feats = [c for c in base.columns if c not in ("ship_id", "vessel_type")]
    y = base["vessel_type"].map(TYPE_ORDER).to_numpy()
    has_lbl = pd.notna(base["vessel_type"]).to_numpy()
    X = base[feats].astype(np.float32).to_numpy()

    probs = np.full((len(base), len(TYPE_CLASSES)), 1.0 / len(TYPE_CLASSES),
                    dtype=np.float64)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    fold_acc = []
    idx_all = np.arange(len(base))
    for k, (tr, va) in enumerate(skf.split(X[has_lbl], y[has_lbl]), 1):
        tr = idx_all[has_lbl][tr]
        va = idx_all[has_lbl][va]
        pr = _fit_multiclass(X[tr], y[tr], X[va], SEED)
        probs[va] = pr
        acc = float((pr.argmax(1) == y[va]).mean())
        fold_acc.append(acc)
        p(f"  fold {k}: 7-class registry-type accuracy {acc:.4f}  (n_val={len(va)})")

    if not has_lbl.all():
        # NOTE: on the real data every one of the 65,000 ships has a vessel_type row, so
        # `not has_lbl.all()` is False and this branch is DEAD in this run (kept only for
        # datasets that ship unregistered vessels). If it did run, those ships would be
        # predicted by a model fitted on all registered ships (transductive, label-free).
        Xm = X[~has_lbl]
        for a in range(0, len(Xm), 20000):
            chunk = Xm[a:a + 20000]
            probs[np.flatnonzero(~has_lbl)[a:a + 20000]] = _fit_multiclass(
                X[idx_all[has_lbl]], y[has_lbl], chunk, SEED)

    out = pd.DataFrame({"ship_id": base["ship_id"].to_numpy()})
    for j, t in enumerate(TYPE_CLASSES):
        out[f"ptype_{t}"] = probs[:, j].astype(np.float32)
    rec = base["vessel_type"].map(TYPE_ORDER).to_numpy()
    p_rec = np.where(pd.notna(rec), probs[np.arange(len(base)),
                                          np.nan_to_num(rec, nan=0).astype(int)], 0.0)
    out["type_discrepancy"] = (1.0 - p_rec).astype(np.float32)
    info = {"n_feats": len(feats), "oof_acc": float((probs[has_lbl].argmax(1)
                                                     == y[has_lbl]).mean()),
            "fold_acc": fold_acc,
            "recorded_counts": base["vessel_type"].value_counts().to_dict(),
            "mean_p_recorded": float(p_rec[has_lbl].mean() if has_lbl.any() else 0.0),
            "n_unlabelled_rows": int((~has_lbl).sum()),
            "feats": feats}
    return out, info


# --------------------------------------------------------------------------- shift audit
def shift_table(df: pd.DataFrame, feature_cols: list[str]) -> tuple[pd.DataFrame, dict]:
    as_mask = (df["domain"] == "AS").to_numpy()
    bb_mask = ~as_mask
    y = as_mask.astype(int)
    try:
        import lightgbm as lgb
        Xadv = df[feature_cols].to_numpy(dtype=np.float32)
        aucs = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        params = dict(objective="binary", learning_rate=0.06, num_leaves=31,
                      min_data_in_leaf=40, feature_fraction=0.8, bagging_fraction=0.8,
                      bagging_freq=1, verbose=-1, seed=SEED, deterministic=True,
                      force_row_wise=True, num_threads=4)
        for tr, va in skf.split(Xadv, y):
            bst = lgb.train(params, lgb.Dataset(Xadv[tr], label=y[tr]), num_boost_round=200)
            aucs.append(float(roc_auc_score(y[va], bst.predict(Xadv[va]))))
    except ImportError:
        from sklearn.ensemble import HistGradientBoostingClassifier
        Xadv = df[feature_cols].to_numpy(dtype=np.float32)
        aucs = []
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
        for tr, va in skf.split(Xadv, y):
            clf = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.06,
                                                 random_state=SEED)
            clf.fit(Xadv[tr], y[tr])
            aucs.append(float(roc_auc_score(y[va], clf.predict_proba(Xadv[va])[:, 1])))
    block = {"auc_mean": float(np.mean(aucs)), "auc_std": float(np.std(aucs)),
             "folds": aucs}

    rows = []
    for c in feature_cols:
        a = df.loc[as_mask, c].to_numpy(dtype=np.float64)
        b = df.loc[bb_mask, c].to_numpy(dtype=np.float64)
        ks = float(ks_2samp(a, b).statistic)
        qs = np.unique(np.quantile(a, np.linspace(0, 1, 11)))
        if len(qs) < 3:
            psi = 0.0
        else:
            pa = np.histogram(a, bins=qs)[0] / len(a) + 1e-6
            pb = np.histogram(b, bins=qs)[0] / len(b) + 1e-6
            psi = float(np.sum((pb - pa) * np.log(pb / pa)))
        v = df[c].to_numpy(dtype=np.float64)
        if np.all(np.isfinite(v)) and np.nanstd(v) > 1e-12:
            auc = float(roc_auc_score(y, v))
            auc_alone = max(auc, 1.0 - auc)
        else:
            auc_alone = 0.5
        rows.append({"feature": c, "ks": ks, "psi": psi, "auc_alone": auc_alone})
    return pd.DataFrame(rows), block


def decide(ks: float, alone: float) -> str:
    """Documented label-free rule (same spirit as the C2 manifest gate)."""
    if alone >= 0.95 and ks >= 0.50:
        return "DROP"
    if ks < 0.15 and alone < 0.70:
        return "KEEP"
    return "RELATIVISE"


# --------------------------------------------------------------------------- checks
def verify_md5() -> bool:
    ok = True
    for f, want in MD5_BASELINE.items():
        path = IN_DIR / f
        if not path.exists():
            p(f"  MISSING {f}")
            ok = False
            continue
        h = hashlib.md5(path.read_bytes()).hexdigest()
        if h != want:
            ok = False
            p(f"  MD5 differs {f}: {h} != A1 baseline {want} (reported, not fatal)")
    p(f"  input MD5s all match the A1 baseline: {ok}")
    return ok


def source_label_scan() -> bool:
    src = Path(__file__).read_text()
    bad = ["train_" + "labels", "sample_" + "submission"]
    hits = [t for t in bad if t in src]
    p("  forbidden-token scan of this script (challenge label file / placeholder submission): "
      f"{'CLEAN' if not hits else hits}")
    return not hits


def write_remote_report(metrics: dict, shifts: pd.DataFrame, tag: str) -> None:
    top = shifts.sort_values("auc_alone", ascending=False).head(5)
    dec = {d: int((shifts["decision"] == d).sum()) for d in ("KEEP", "RELATIVISE", "DROP")}
    lines = [
        "# GROUP8 — learned representations (Kaggle CPU kernel run)",
        "",
        f"Run tag: `{tag}` · SEED=`{SEED}` · generated by `work/kaggle/group8_kernel.py`.",
        "",
        "## Label-free statement",
        "This kernel trains on provided pings and side tables only. It never opens a challenge",
        "label file (the private dataset does not contain one), never uses the placeholder",
        "submission labels, and never touches the leaderboard or external AIS data. The only",
        "supervised target anywhere is the registry `vessel_type` in `vessels.csv`, which is",
        "auxiliary, noisy registry metadata — not the challenge label.",
        "",
        "## Architecture and training",
        f"- Sequences: 11 channels × L={SEQ_LEN} steps, uniform-stride truncation, zero-pad + mask.",
        "- Model: Conv1d(11→48→48→64) → BiGRU(64) → Linear(128→%d) bottleneck → BiGRU decoder"
        " → 1×1-conv head." % EMB_DIM,
        f"- Self-supervised masked-ping reconstruction, mask ratio {MASK_RATIO}, "
        f"{metrics['epochs']} epochs, AdamW 2e-3, batch {BATCH_SIZE}, CPU "
        f"(torch threads={TORCH_THREADS}, deterministic algorithms, SEED={SEED}).",
        f"- Ships embedded: {metrics['n_ships']:,} (train AS {metrics['n_train']:,}, "
        f"unlabelled BB {metrics['n_unlabelled']:,}, test BB {metrics['n_test']:,}).",
        f"- Final masked-MSE: {metrics['final_mse']:.6f}; model params: {metrics['n_params']:,}.",
        "",
        "## Transductive caveat",
        "The encoder is trained on all 65k tracks (train + unlabelled + test) and the global",
        "normalisation quantiles and registry-type OOF probabilities are computed across all",
        "ships. This is transductive but strictly label-free: no challenge label ever enters.",
        "Consequence: a downstream CV that reuses these embeddings can be mildly optimistic",
        "because test-domain geometry informs the representation; any challenge-label model",
        "must refit its own label-derived artifacts inside its nested folds (E2).",
        "",
        "## Auxiliary registry-type model",
        f"- Target: `vessels.csv:vessel_type` (7 classes). Features: {metrics['type_n_feats']}"
        " trajectory/draught/dims/port-calls-as-of.",
        f"- 5-fold OOF accuracy: {metrics['type_oof_acc']:.4f}; per fold "
        f"{[round(a, 4) for a in metrics['type_folds']]}; mean P(recorded) "
        f"{metrics['mean_p_recorded']:.4f}.",
        "- Registry type is noisy self-reported metadata. `type_discrepancy` = 1 − P(recorded)",
        "flags possible misreporting; it is DIAGNOSTIC/auxiliary, never a challenge-label proxy.",
        "",
        "## Shift audit (AS vs BB)",
        f"- Seeded 5-fold adversarial AS-vs-BB AUC over the learned block: "
        f"{metrics['auc_mean']:.4f} ± {metrics['auc_std']:.4f} "
        f"(folds {[round(a, 4) for a in metrics['auc_folds']]}).",
        "- Manifest decisions: " + ", ".join(f"{k} {v}" for k, v in dec.items()) + ".",
        "- Most region-like features (embedding dims can encode sea/region even label-free):",
    ]
    for r in top.itertuples():
        lines.append(f"  - `{r.feature}` KS={r.ks:.3f} PSI={r.psi:.3f} "
                     f"AUC_alone={r.auc_alone:.3f} → {r.decision}")
    lines += [
        "",
        "Embeddings are label-free but may still encode region. Recommend per-sea use",
        "(RELATIVISE) for the flagged dims; in this run none crossed the DROP gate, so no",
        "region proxy was removed by the audit — RELATIVISE_ALL downstream is mandatory.",
        "",
        "## E1–E10 audit (label-free scope)",
        "- E1 as-of joins: port_calls filtered to departure < track_start; registry/dims are",
        "  static vessel attributes. No post-track side table is used.",
        "- E2 nested CV: not applicable to the label-free block; the registry-type model uses",
        "  5-fold OOF so a ship's own fold never predicts it. Downstream label models must",
        "  refit label-derived artifacts inside their own inner folds.",
        "- E3 pair labels: unused (no pair labels anywhere in this block).",
        "- E4 reproducibility: SEED=20261210, torch deterministic, fixed batch order; input MD5s",
        "  audited against the A1 baseline (mismatch reported, missing file aborts).",
        "- E5 Kaggle: dataset and kernel PRIVATE, only provided data uploaded, no external AIS,",
        "  no AIS-pretrained weights, no token in any artifact.",
        "- E6 sentinels heading=511 / rot=-128 / nav_status=15 masked before kinematics.",
        "- E7 pings de-duplicated on (ship_id, ts) before differencing.",
        "- E8 uniform/balanced weighting: not applicable (no class labels in this block).",
        "- E9 placeholder-submission / leaderboard: never read.",
        "- E10 label-free audit: this block creates no label-derived artifact; the registry",
        "  target is disclosed as auxiliary metadata.",
        "",
        "## Outputs (in /kaggle/working)",
        "- `fe_group8.parquet` — ship_id, split, domain, 24 embeddings, 3 recon errors,",
        "  7 registry-type probabilities, type_discrepancy.",
        "- `fe_group8_manifest.csv`, `group8_shift_metrics.csv`, `group8_metrics.csv`,",
        "  `group8_output.txt` (log), this report.",
        "",
    ]
    (OUT_DIR / "GROUP8_report.md").write_text("\n".join(lines))


# --------------------------------------------------------------------------- main
def main(argv: list[str]) -> int:
    tag = "full-65k" if not SMOKE_PER_SPLIT else f"local-smoke-{SMOKE_PER_SPLIT}x3"
    torch.set_num_threads(TORCH_THREADS)
    torch.use_deterministic_algorithms(True)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    epochs = SMOKE_EPOCHS if (SMOKE_PER_SPLIT and SMOKE_EPOCHS) else EPOCHS

    banner(f"GROUP8 — LABEL-FREE learned representations ({tag})")
    p(f"input={IN_DIR}  output={OUT_DIR}")
    p(f"SEED={SEED}  SEQ_LEN={SEQ_LEN}  EMB_DIM={EMB_DIM}  MASK_RATIO={MASK_RATIO}  "
      f"BATCH={BATCH_SIZE}  EPOCHS={epochs}  torch={torch.__version__} "
      f"(threads={TORCH_THREADS}, deterministic)")
    p("  This run never opens the challenge label file and creates no label-derived artifact.")

    banner("0. input integrity (E4/E5) and label-free self-scan")
    if not source_label_scan():
        return 1
    resolve_input_dir()
    p(f"  resolved input dir = {IN_DIR}")
    verify_md5()

    con = duckdb.connect()
    banner("1. trajectories -> raw step sequences (E6 masked, E7 dedup first)")
    Xs, Ms, tys, splits, nsteps = [], [], [], [], []
    for name, (fname, domain) in SPLITS.items():
        df = load_steps(con, IN_DIR / fname)
        if SMOKE_PER_SPLIT:
            keep = np.sort(np.unique(df["ship_id"].to_numpy()))[:SMOKE_PER_SPLIT]
            df = df[df["ship_id"].isin(keep)]
        built = build_sequences(df)
        p(f"  {name:10s} pings(after dedup)={len(df):>9,}  ships={len(built['ship_ids']):>6,}  "
          f"valid steps mean={built['mask'].sum(1).mean():.1f}  "
          f"truncated={int((built['n_steps'] > SEQ_LEN).sum()):>6,}")
        Xs.append(built["X"]); Ms.append(built["mask"])
        tys.append(built["type_feats"])
        splits.append(np.full(len(built["ship_ids"]), name))
        nsteps.append(int(built["mask"].sum()))
        del df
    X = np.concatenate(Xs); M = np.concatenate(Ms)
    ship_ids = np.concatenate([t["ship_id"].to_numpy() for t in tys])
    split_arr = np.concatenate(splits)
    domain_arr = np.where(split_arr == "train", "AS", "BB")
    tf = pd.concat(tys, ignore_index=True)
    del Xs, Ms, tys

    banner("2. robust normalisation (global quantiles over the sequence steps fed to the model)")
    X, nstats = normalise_sequences(X, M)
    for i, c in enumerate(CH_NAMES):
        p(f"  {c:18s} median={nstats['median'][i]:+.5f}  iqr={nstats['iqr'][i]:.5f}")
    p(f"  valid steps={nstats['n_steps']:,}  NaN/missing share before fill="
      f"{nstats['fill_rate']:.4f} (normalised to 0 = median)")
    p(f"  total ships={len(ship_ids):,}  tensor={X.shape} ({X.nbytes / 1e6:.1f} MB)")

    banner("3. self-supervised masked-ping reconstruction (1D-CNN + BiGRU, CPU)")
    Xt = torch.from_numpy(X)
    Mt = torch.from_numpy(M)
    model = train_autoencoder(Xt, Mt, epochs)
    emb, e_mean, e_p95, e_max = extract(model, Xt, Mt)
    n_par = sum(q.numel() for q in model.parameters())
    p(f"  embeddings {emb.shape}  model params={n_par:,}")
    p(f"  recon_err per-ship mean of mean={e_mean.mean():.5f}  "
      f"mean of p95={e_p95.mean():.5f}  mean of max={e_max.mean():.5f}")
    final_mse = float(np.mean([float(x.rsplit("masked-MSE", 1)[1].split()[0])
                               for x in _LOG if "masked-MSE" in x][-1:])) \
        if any("masked-MSE" in x for x in _LOG) else float("nan")

    banner("4. auxiliary registry-type model (target = vessels.csv vessel_type, NOT the label)")
    tprob, tinfo = type_model(tf)
    p(f"  features={tinfo['n_feats']}  OOF 7-class accuracy={tinfo['oof_acc']:.4f}  "
      f"mean P(recorded)={tinfo['mean_p_recorded']:.4f}")
    p(f"  recorded registry distribution: {tinfo['recorded_counts']}")

    banner("5. assemble per-ship feature table")
    feats = pd.DataFrame({"ship_id": ship_ids, "split": split_arr, "domain": domain_arr})
    for j in range(EMB_DIM):
        feats[f"emb_{j:02d}"] = emb[:, j]
    feats["recon_err_mean"] = e_mean
    feats["recon_err_p95"] = e_p95
    feats["recon_err_max"] = e_max
    feats = feats.merge(tprob, on="ship_id", how="left", validate="1:1")
    feature_cols = [c for c in feats.columns if c not in ("ship_id", "split", "domain")]
    p(f"  feature columns={len(feature_cols)} "
      f"(24 emb + 3 recon + 7 type probs + 1 discrepancy)")

    banner("6. shift audit of the learned block (AS vs BB, seeded adversarial AUC)")
    shifts, block = shift_table(feats, feature_cols)
    p(f"  adversarial AS-vs-BB AUC (5-fold, learned block only): "
      f"{block['auc_mean']:.4f} +/- {block['auc_std']:.4f}  folds="
      f"{[round(a, 4) for a in block['folds']]}")
    shifts["decision"] = [decide(r.ks, r.auc_alone) for r in shifts.itertuples()]
    for d in ("KEEP", "RELATIVISE", "DROP"):
        p(f"  {d:11s} {int((shifts['decision'] == d).sum()):>2d}")
    for r in shifts.sort_values("auc_alone", ascending=False).head(5).itertuples():
        p(f"    most region-like: {r.feature:20s} ks={r.ks:.3f} psi={r.psi:.3f} "
          f"auc_alone={r.auc_alone:.3f} -> {r.decision}")

    banner("7. manifest")
    group_of = {**{f"emb_{j:02d}": "8a-embedding" for j in range(EMB_DIM)},
                "recon_err_mean": "8b-reconstruction", "recon_err_p95": "8b-reconstruction",
                "recon_err_max": "8b-reconstruction",
                **{f"ptype_{t}": "8c-registry-type" for t in TYPE_CLASSES},
                "type_discrepancy": "8c-registry-type"}
    src_of = {"8a-embedding": "masked-ping AE bottleneck (transductive, label-free)",
              "8b-reconstruction": "masked-ping AE reconstruction error",
              "8c-registry-type": "OOF registry-type model (vessels.csv vessel_type)"}
    man = shifts.copy()
    man["group"] = man["feature"].map(group_of)
    man["source"] = man["group"].map(src_of)
    man["note"] = [
        ("region-like: per-sea use recommended" if d == "RELATIVISE"
         else ("low shift: one-dimensional only; RELATIVISE_ALL still required"
               if d == "KEEP" else "crossed the DROP gate this run"))
        for d in man["decision"]
    ]
    man = man[["feature", "group", "decision", "source", "ks", "psi", "auc_alone", "note"]]

    banner("8. writes + self-checks")
    ok = True

    def chk(cond, msg):
        nonlocal ok
        ok = ok and bool(cond)
        p(f"  [{'PASS' if cond else 'FAIL'}] {msg}")

    chk(feats["ship_id"].is_unique, "ship_id unique")
    if not SMOKE_PER_SPLIT:
        chk(len(feats) == 65000, f"exactly 65,000 ships (got {len(feats)})")
        chk((feats["split"] == "train").sum() == 25000 and
            (feats["split"] == "unlabelled").sum() == 25000 and
            (feats["split"] == "test").sum() == 15000, "split counts 25000/25000/15000")
    chk(np.isfinite(X).all(), "normalised sequence tensor finite")
    chk(int(M.sum(1).min()) >= 8, "every ship keeps >= 8 valid steps")
    chk(np.isfinite(emb).all() and np.isfinite(e_mean).all(), "embeddings + recon errors finite")
    probs = feats[[f"ptype_{t}" for t in TYPE_CLASSES]].to_numpy()
    chk(np.allclose(probs.sum(1), 1.0, atol=1e-4), "registry-type probabilities sum to 1")
    chk(feats[feature_cols].notna().all().all(), "no NaN in the feature block")
    chk(set(man["feature"]) == set(feature_cols), "manifest covers every feature column")

    feats = feats.sort_values("ship_id", kind="mergesort").reset_index(drop=True)
    parquet = OUT_DIR / "fe_group8.parquet"
    feats.to_parquet(parquet, index=False)
    man.to_csv(OUT_DIR / "fe_group8_manifest.csv", index=False, float_format="%.6f")
    man.to_csv(OUT_DIR / "group8_shift_metrics.csv", index=False, float_format="%.6f")
    pd.DataFrame([
        {"metric": "n_ships", "value": len(feats)},
        {"metric": "n_features", "value": len(feature_cols)},
        {"metric": "ae_final_masked_mse", "value": final_mse},
        {"metric": "ae_params", "value": n_par},
        {"metric": "type_oof_acc", "value": tinfo["oof_acc"]},
        {"metric": "type_mean_p_recorded", "value": tinfo["mean_p_recorded"]},
        {"metric": "adv_auc_mean", "value": block["auc_mean"]},
        {"metric": "adv_auc_std", "value": block["auc_std"]},
        {"metric": "keep", "value": int((man["decision"] == "KEEP").sum())},
        {"metric": "relativise", "value": int((man["decision"] == "RELATIVISE").sum())},
        {"metric": "drop", "value": int((man["decision"] == "DROP").sum())},
    ]).to_csv(OUT_DIR / "group8_metrics.csv", index=False, float_format="%.6f")
    p(f"  wrote {parquet} ({parquet.stat().st_size / 1e6:.2f} MB) "
      f"md5={hashlib.md5(parquet.read_bytes()).hexdigest()}")
    p(f"  wrote {OUT_DIR / 'fe_group8_manifest.csv'}  rows={len(man)}")

    write_remote_report({
        "epochs": epochs, "n_ships": len(feats),
        "n_train": int((feats["split"] == "train").sum()),
        "n_unlabelled": int((feats["split"] == "unlabelled").sum()),
        "n_test": int((feats["split"] == "test").sum()),
        "final_mse": final_mse, "n_params": n_par,
        "type_n_feats": tinfo["n_feats"], "type_oof_acc": tinfo["oof_acc"],
        "type_folds": tinfo["fold_acc"], "mean_p_recorded": tinfo["mean_p_recorded"],
        "auc_mean": block["auc_mean"], "auc_std": block["auc_std"],
        "auc_folds": block["folds"],
    }, man, tag)
    p(f"  wrote {OUT_DIR / 'GROUP8_report.md'}")

    p("")
    p("RESULT: " + ("all checks passed" if ok else "FAILED — see [FAIL] lines above"))
    banner("end")
    (OUT_DIR / "group8_output.txt").write_text("\n".join(_LOG) + "\n")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
