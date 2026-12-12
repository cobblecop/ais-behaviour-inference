#!/usr/bin/env python
"""SEQ-PRETRAIN — self-supervised pretraining on all 65k tracks + supervised 18-class fine-tune.

LABEL DISCIPLINE: pretraining uses PINGS ONLY (label-free) over train+unlabelled+test tracks.
The supervised fine-tune uses TRAIN labels only (train_labels.csv + C1 folds + CONFLEARN
soft_conflict weights). No test/unlabelled labels, no sample_submission, no leaderboard tuning,
no external AIS. Kaggle token is read from the shell env only and never appears in code/artifacts.

Pipeline
 1. Per-ship step sequences, 11 channels (identical to the SEQ/Group-8 representation):
    dt, step dist, dsog, d_cog, heading-cog diff (511 masked), sog-current, receiver, rssi,
    dist_shore, depth, nav_status. Dedup on (ship_id, ts), deterministic sort, L=64 steps.
 2. Self-supervised pretraining on all 65k tracks (label-free): masked STEP + CHANNEL
    reconstruction. Encoder = Conv1d stack -> BiGRU (per-step states); a linear decoder
    reconstructs the original 11-channel steps at the masked positions (masked MSE).
 3. Fine-tune on the 25k labelled tracks: reuse the pretrained encoder, add the additive-attention
    pooling head, 18-way weighted CE (class-balanced x CONFLEARN soft_conflict weights), 5 C1
    outer folds with INNER-fold early stopping (never on the outer fold). Test probs via a
    full-train fit at the median best epoch.

Artifacts (to $SEQP_OUT): seqp_oof_probs.parquet (25,000x22), seqp_test_probs.parquet
(15,000x20), seqp_metrics.csv, seqp_per_class.csv, seqp_fold_metrics.csv, SEQP_report.md, config.

Env (defaults = Kaggle paths):
  SEQP_DATA_DIR  dir with train/test/unlabelled_pings.parquet (default /kaggle/input/dark-fleet-group8-data)
  SEQP_LABELS    train_labels.csv              (default /kaggle/input/dark-fleet-seq-labels/train_labels.csv)
  SEQP_FOLDS     c1_folds_primary.csv          (default .../c1_folds_primary.csv)
  SEQP_CLEAN     conflearn_cleaned_labels.csv  (default .../conflearn_cleaned_labels.csv)
  SEQP_OUT       output dir (default /kaggle/working)
  SEQP_SMOKE=1   tiny local smoke run (CPU, few ships/folds/epochs)
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, precision_recall_fscore_support

SEED = 20261210
N_CLASS = 18
SMOKE = os.environ.get("SEQP_SMOKE") == "1"


def _resolve(default: str, fname: str) -> Path:
    if default and Path(default).exists():
        return Path(default)
    root = Path("/kaggle/input")
    if root.exists():
        hits = sorted(root.rglob(fname))
        if hits:
            return hits[0]
    return Path(default or fname)


DATA_DIR = Path(os.environ.get("SEQP_DATA_DIR", "/kaggle/input/dark-fleet-group8-data"))
if not (DATA_DIR / "train_pings.parquet").exists() and Path("/kaggle/input").exists():
    _hits = sorted(Path("/kaggle/input").rglob("train_pings.parquet"))
    if _hits:
        DATA_DIR = _hits[0].parent
LABELS = _resolve(os.environ.get("SEQP_LABELS", "/kaggle/input/dark-fleet-seq-labels/train_labels.csv"),
                  "train_labels.csv")
FOLDS = _resolve(os.environ.get("SEQP_FOLDS", "/kaggle/input/dark-fleet-seq-labels/c1_folds_primary.csv"),
                 "c1_folds_primary.csv")
CLEAN = _resolve(os.environ.get("SEQP_CLEAN",
                 "/kaggle/input/dark-fleet-seq-labels/conflearn_cleaned_labels.csv"),
                 "conflearn_cleaned_labels.csv")
OUT = Path(os.environ.get("SEQP_OUT", "/kaggle/working"))
L = 16 if SMOKE else 64
PRE_EPOCHS = 2 if SMOKE else 20
MAX_EPOCHS = 2 if SMOKE else 20
PATIENCE = 1 if SMOKE else 3
BATCH = 64 if SMOKE else 256
LR = 1e-3
LR_FT = 8e-4
P_STEP = 0.15
P_CHAN = 0.10
HID = 96
WEIGHT_DECAY = 1e-4

LOG: list[str] = []


def p(*a):
    line = " ".join(str(x) for x in a)
    print(line, flush=True)
    LOG.append(line)


def haversine(lat1, lon1, lat2, lon2):
    r = 6371.0088
    p1 = np.radians(lat1)
    p2 = np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2 - lon1)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * r * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def circular_diff(a, b):
    return np.abs(((b - a + 180) % 360) - 180)


PING_COLS = ["ship_id", "ts", "lat", "lon", "sog", "cog", "heading", "rot", "nav_status",
             "receiver", "rssi", "dist_shore_km", "depth_m", "current_speed"]


def build_split(name: str):
    """Return (ships, X[n,L,11], M[n,L]) for one ping split. Label-free."""
    d = pd.read_parquet(DATA_DIR / f"{name}_pings.parquet", columns=PING_COLS)
    d = d.drop_duplicates(["ship_id", "ts"], keep="first")
    d = d.sort_values(["ship_id", "ts"], kind="mergesort").reset_index(drop=True)
    ship = d["ship_id"].to_numpy()
    ts = d["ts"].to_numpy(np.int64)
    lat = d["lat"].to_numpy(float)
    lon = d["lon"].to_numpy(float)
    sog = d["sog"].to_numpy(float)
    cog = d["cog"].to_numpy(float)
    heading = d["heading"].to_numpy(float)
    nav = d["nav_status"].to_numpy(float)
    rssi = d["rssi"].to_numpy(float)
    dshore = d["dist_shore_km"].to_numpy(float)
    depth = d["depth_m"].to_numpy(float)
    cur = d["current_speed"].to_numpy(float)
    recv = pd.factorize(d["receiver"].astype("string"))[0]

    same = ship[1:] == ship[:-1]
    dt = np.diff(ts).astype(float)
    ok = same & (dt > 0)
    dist = haversine(lat[:-1], lon[:-1], lat[1:], lon[1:])
    dsog = np.abs(np.diff(sog))
    dcog = circular_diff(cog[:-1], cog[1:])
    hdg_ok = (heading[1:] != 511) & (heading[:-1] != 511)
    hdgcog = np.where(hdg_ok, circular_diff(heading[:-1], heading[1:]), 0.0)
    feats = np.column_stack([
        np.clip(dt, 0, 21600) / 21600.0,
        np.clip(dist, 0, 50) / 50.0,
        np.clip(dsog, 0, 10) / 10.0,
        dcog / 180.0,
        hdgcog / 180.0,
        np.clip((sog[1:] - cur[1:]) / 10.0, -1, 1),
        np.clip(recv[1:] / 8.0, 0, 1),
        np.clip((rssi[1:] + 110) / 30.0, 0, 2),
        np.clip(dshore[1:] / 500.0, 0, 1),
        np.clip(np.log1p(np.maximum(depth[1:], 0)) / 10.0, 0, 1),
        np.clip(nav[1:] / 15.0, 0, 1),
    ]).astype(np.float32)
    feats = np.where(ok[:, None], feats, 0.0)
    step_ship = ship[1:][ok]
    feats = feats[ok]

    order = np.argsort(step_ship, kind="mergesort")
    step_ship = step_ship[order]
    feats = feats[order]
    ships = np.unique(step_ship)
    X = np.zeros((len(ships), L, feats.shape[1]), dtype=np.float32)
    M = np.zeros((len(ships), L), dtype=np.float32)
    bounds = np.searchsorted(step_ship, ships, side="left")
    ends = np.searchsorted(step_ship, ships, side="right")
    for i, (b, e) in enumerate(zip(bounds, ends)):
        n = e - b
        if n <= 0:
            continue
        idx = np.linspace(0, n - 1, min(n, L)).round().astype(int)
        X[i, :len(idx)] = feats[b + idx]
        M[i, :len(idx)] = 1.0
    p(f"  [{name}] ships={len(ships):,} steps={len(feats):,} L={L}")
    return ships, X, M


class Encoder(nn.Module):
    """Conv1d stack -> BiGRU; returns per-step states (B, L, 2*HID). Label-free trunk."""

    def __init__(self, n_feat, hid=HID):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(n_feat, hid, 5, padding=2), nn.BatchNorm1d(hid), nn.ReLU(),
            nn.Conv1d(hid, hid, 3, padding=1), nn.BatchNorm1d(hid), nn.ReLU(),
        )
        self.gru = nn.GRU(hid, hid, batch_first=True, bidirectional=True)

    def forward(self, x):
        h = self.conv(x.transpose(1, 2)).transpose(1, 2)
        h, _ = self.gru(h)
        return h


class AttnHead(nn.Module):
    def __init__(self, n_class=N_CLASS, hid=HID):
        super().__init__()
        self.att = nn.Linear(2 * hid, 1)
        self.mlp = nn.Sequential(nn.Dropout(0.3), nn.Linear(2 * hid, 128), nn.ReLU(),
                                 nn.Dropout(0.3), nn.Linear(128, n_class))

    def forward(self, h, mask):
        a = self.att(h).squeeze(-1)
        a = a.masked_fill(mask < 0.5, -1e9)
        w = torch.softmax(a, dim=1).unsqueeze(-1)
        z = (h * w).sum(1)
        return self.mlp(z)


class SeqNet(nn.Module):
    def __init__(self, n_feat, n_class=N_CLASS, hid=HID):
        super().__init__()
        self.enc = Encoder(n_feat, hid)
        self.head = AttnHead(n_class, hid)

    def forward(self, x, mask):
        return self.head(self.enc(x), mask)


class PretrainNet(nn.Module):
    def __init__(self, n_feat, hid=HID):
        super().__init__()
        self.enc = Encoder(n_feat, hid)
        self.dec = nn.Linear(2 * hid, n_feat)

    def forward(self, x):
        return self.dec(self.enc(x))


def macro_f1(y, pred):
    return float(f1_score(y, pred, labels=list(range(N_CLASS)), average="macro",
                          zero_division=0))


def pretrain_encoder(Xall, Mall, n_feat, device):
    """Masked step+channel reconstruction on all tracks (label-free)."""
    N = len(Xall)
    mu = float(Xall[Mall > 0].mean()) if (Mall > 0).any() else 0.0
    p(f"pretrain: tracks={N:,} steps/valid={int(Mall.sum()):,} mean_feat={mu:.4f} "
      f"epochs={PRE_EPOCHS} L={L} p_step={P_STEP} p_chan={P_CHAN}")
    model = PretrainNet(n_feat).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    g = torch.Generator(device="cpu").manual_seed(SEED)
    losses = []
    budget = 60 * (12 if SMOKE else 45)
    t_start = time.time()
    for ep in range(PRE_EPOCHS):
        perm = torch.randperm(N, generator=g)
        tot, cnt = 0.0, 0
        model.train()
        for i in range(0, N, BATCH):
            idx = perm[i:i + BATCH].numpy()
            xb = torch.tensor(Xall[idx], device=device)
            mb = torch.tensor(Mall[idx], device=device)
            b = xb.shape[0]
            step_mask = (torch.rand(b, L, device=device) < P_STEP).float()
            chan_mask = (torch.rand(b, n_feat, device=device) < P_CHAN).float()
            m = (step_mask[:, :, None] + chan_mask[:, None, :]).clamp(0, 1)
            m = m * mb[:, :, None]                      # only valid steps are targets
            xin = xb * (1.0 - m)
            rec = model(xin)
            denom = m.sum().clamp(min=1.0)
            loss = (((rec - xb) ** 2) * m).sum() / denom
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 3.0)
            opt.step()
            tot += float(loss.detach()) * b
            cnt += b
        ep_loss = tot / max(cnt, 1)
        losses.append(round(ep_loss, 6))
        p(f"  pretrain epoch {ep + 1}/{PRE_EPOCHS}: masked-MSE={ep_loss:.5f} "
          f"({time.time() - t_start:.0f}s)")
        if time.time() - t_start > budget:
            p(f"  pretrain time budget reached ({budget}s); stopping early")
            break
    return model, losses


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
    except Exception:
        pass
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    p(f"SEQP start smoke={SMOKE} device={device} L={L}")
    if Path("/kaggle/input").exists():
        p("input tree: " + ", ".join(sorted(x.name for x in Path("/kaggle/input").iterdir())))
    p(f"paths: data={DATA_DIR} labels={LABELS} folds={FOLDS} clean={CLEAN}")
    for _f in (LABELS, FOLDS, CLEAN, DATA_DIR / "train_pings.parquet"):
        if not Path(_f).exists():
            p(f"FATAL: required input missing: {_f}")
            return 3

    lab = pd.read_csv(LABELS)
    classes = sorted(lab["label"].unique().tolist())
    assert len(classes) == N_CLASS, f"expected {N_CLASS} classes, got {len(classes)}"
    cls_idx = {c: i for i, c in enumerate(classes)}
    folds_df = pd.read_csv(FOLDS).set_index("ship_id")
    clean = pd.read_csv(CLEAN).set_index("ship_id")
    ymap_all = lab.set_index("ship_id")["label"]

    tr_ships, Xtr, Mtr = build_split("train")
    te_ships, Xte, Mte = build_split("test")
    un_ships, Xun, Mun = build_split("unlabelled")

    if SMOKE:
        rng = np.random.default_rng(SEED)
        def sub(ships, X, M, n):
            k = min(n, len(ships))
            pick = np.sort(rng.choice(len(ships), size=k, replace=False))
            return ships[pick], X[pick], M[pick]
        tr_ships, Xtr, Mtr = sub(tr_ships, Xtr, Mtr, 1200)
        te_ships, Xte, Mte = sub(te_ships, Xte, Mte, 300)
        un_ships, Xun, Mun = sub(un_ships, Xun, Mun, 300)
        p(f"  smoke subset: train={len(tr_ships)} test={len(te_ships)} unlab={len(un_ships)}")

    n_feat = Xtr.shape[2]
    Xall = np.concatenate([Xtr, Xte, Xun], axis=0)
    Mall = np.concatenate([Mtr, Mte, Mun], axis=0)
    p(f"pretrain pool: tracks={len(Xall):,} (train={len(Xtr):,} test={len(Xte):,} "
      f"unlabelled={len(Xun):,}) features={n_feat}")

    # ---------------------------------------------------- 1. self-supervised pretrain
    pre_model, pre_losses = pretrain_encoder(Xall, Mall, n_feat, device)
    enc_state = {k: v.detach().cpu() for k, v in pre_model.enc.state_dict().items()}
    del pre_model

    # ---------------------------------------------------- 2. supervised fine-tune
    ymap = ymap_all
    y = ymap.reindex(tr_ships).map(cls_idx).to_numpy()
    assert not pd.isna(y).any(), "unlabelled train ship in labels"
    y = y.astype(int)
    folds = folds_df["fold"].reindex(tr_ships).to_numpy().astype(int)
    sw = clean["soft_weight"].reindex(tr_ships).fillna(1.0).to_numpy(np.float32)
    p(f"fine-tune train ships={len(y)} positives="
      f"{int((y == cls_idx.get('identity_swap', -1)).sum())}")

    def fit_predict(Xa, Ma, ya, wa, inner_va, Xpred, Mpred, Xpred2=None, Mpred2=None,
                    epochs_override=None):
        keep_tr = ~inner_va
        Xt = torch.tensor(Xa[keep_tr], device=device)
        Mt = torch.tensor(Ma[keep_tr], device=device)
        yt = torch.tensor(ya[keep_tr], device=device)
        wt = torch.tensor(wa[keep_tr], device=device)
        Xv = torch.tensor(Xa[inner_va], device=device)
        Mv = torch.tensor(Ma[inner_va], device=device)
        yv = ya[inner_va]
        n_tr = len(yt)
        vc = np.bincount(ya[keep_tr], minlength=N_CLASS).astype(float)
        cw = np.where(vc > 0, n_tr / (N_CLASS * np.maximum(vc, 1)), 0.0).astype(np.float32)
        cw_t = torch.tensor(cw, device=device)

        model = SeqNet(Xt.shape[2]).to(device)
        model.enc.load_state_dict(enc_state)        # <-- pretrained encoder init
        opt = torch.optim.AdamW(model.parameters(), lr=LR_FT, weight_decay=WEIGHT_DECAY)
        best_f1, best_state, bad, ep = -1.0, None, 0, -1
        max_ep = epochs_override if epochs_override is not None else MAX_EPOCHS
        for ep in range(max_ep):
            model.train()
            perm = torch.randperm(n_tr, device=device)
            for i in range(0, n_tr, BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad()
                logits = model(Xt[idx], Mt[idx])
                loss = F.cross_entropy(logits, yt[idx], weight=cw_t, reduction="none")
                loss = (loss * wt[idx]).mean()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 3.0)
                opt.step()
            if epochs_override is not None:
                continue
            model.eval()
            with torch.no_grad():
                pv = model(Xv, Mv).argmax(1).cpu().numpy()
            f1v = macro_f1(yv, pv)
            if f1v > best_f1 + 1e-6:
                best_f1, bad = f1v, 0
                best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                bad += 1
                if bad >= PATIENCE:
                    break
        if best_state is not None:
            model.load_state_dict(best_state)
        model.eval()

        def pred(Xq, Mq):
            if Xq is None:
                return None
            out = []
            with torch.no_grad():
                for i in range(0, len(Xq), 512):
                    lg = model(torch.tensor(Xq[i:i + 512], device=device),
                               torch.tensor(Mq[i:i + 512], device=device))
                    out.append(torch.softmax(lg, 1).cpu().numpy())
            return np.concatenate(out)

        return pred(Xpred, Mpred), pred(Xpred2, Mpred2), best_f1, ep + 1

    fold_ids = sorted(np.unique(folds).tolist())
    if SMOKE:
        fold_ids = fold_ids[:2]
    P_oof = np.full((len(y), N_CLASS), np.nan, dtype=np.float32)
    best_epochs = []
    fold_rows = []
    for k in fold_ids:
        va = folds == k
        inner = folds == fold_ids[(fold_ids.index(k) + 1) % len(fold_ids)]
        po, _, inner_f1, be = fit_predict(Xtr, Mtr, y, sw, inner, Xtr[va], Mtr[va])
        P_oof[va] = po
        best_epochs.append(be)
        pred = po.argmax(1)
        fold_rows.append(dict(fold=int(k), n=int(va.sum()),
                              macro_f1=round(macro_f1(y[va], pred), 4),
                              top1=round(float((pred == y[va]).mean()), 4)))
        p(f"  fold {k}: inner_f1={inner_f1:.4f} epochs={be} "
          f"outer macro-F1={fold_rows[-1]['macro_f1']} top1={fold_rows[-1]['top1']}")

    covered = np.isin(folds, fold_ids)
    assert not np.isnan(P_oof[covered]).any(), "OOF predictions incomplete"
    pred_all = P_oof[covered].argmax(1)
    y_eval = y[covered]
    macro = macro_f1(y_eval, pred_all)
    top1 = float((pred_all == y_eval).mean())
    p(f"OOF macro-F1={macro:.4f} top1={top1:.4f} (rows={int(covered.sum())})")

    ep_full = max(1, int(np.median(best_epochs)))
    p(f"full-train fit: epochs={ep_full} (no early stop on test)")
    Pte, _, _, _ = fit_predict(Xtr, Mtr, y, sw, np.zeros(len(y), dtype=bool),
                               Xte, Mte, epochs_override=ep_full)

    # ---------------------------------------------------- artifacts
    oof = pd.DataFrame({"ship_id": tr_ships, "fold": folds, "y": y,
                        "pred": P_oof.argmax(1)})
    for j, c in enumerate(classes):
        oof[f"p_{c}"] = np.round(P_oof[:, j], 8)
    oof.to_parquet(OUT / "seqp_oof_probs.parquet", index=False, compression="zstd")

    test = pd.DataFrame({"ship_id": te_ships, "pred": Pte.argmax(1)})
    for j, c in enumerate(classes):
        test[f"p_{c}"] = np.round(Pte[:, j], 8)
    test.to_parquet(OUT / "seqp_test_probs.parquet", index=False, compression="zstd")

    prec, rec, f1s, sup = precision_recall_fscore_support(y_eval, pred_all,
                                                          labels=list(range(N_CLASS)),
                                                          zero_division=0)
    pd.DataFrame({"cls": classes, "n": sup.astype(int), "precision": np.round(prec, 4),
                  "recall": np.round(rec, 4), "f1": np.round(f1s, 4)}).to_csv(
        OUT / "seqp_per_class.csv", index=False, lineterminator="\n")
    pd.DataFrame(fold_rows).to_csv(OUT / "seqp_fold_metrics.csv", index=False,
                                   lineterminator="\n")
    pd.DataFrame([dict(model="seqp_pretrained_cnn_bigru_attn", oof_macro_f1=round(macro, 4),
                       oof_top1=round(top1, 4)),
                  dict(model="seq_supervised_reference", oof_macro_f1=0.3205),
                  dict(model="tabular_reference_ensemble", oof_macro_f1=0.3791)]).to_csv(
        OUT / "seqp_metrics.csv", index=False, lineterminator="\n")
    cfg = dict(seed=SEED, L=L, pre_epochs=PRE_EPOCHS, max_epochs=MAX_EPOCHS, patience=PATIENCE,
               batch=BATCH, lr_pretrain=LR, lr_finetune=LR_FT, weight_decay=WEIGHT_DECAY,
               hid=HID, p_step=P_STEP, p_chan=P_CHAN, device=str(device), smoke=SMOKE,
               folds=[int(k) for k in fold_ids], best_epochs=[int(b) for b in best_epochs],
               n_features=int(n_feat), classes=classes, pretrain_losses=pre_losses,
               determinism="torch.manual_seed + cudnn.deterministic + "
                           "use_deterministic_algorithms(warn_only) + fixed cpu generator")
    (OUT / "seqp_config.json").write_text(json.dumps(cfg, indent=2) + "\n")

    rep = ["# SEQ-PRETRAIN — self-supervised pretrain (65k) + supervised fine-tune (25k)", "",
           f"- device: `{device}`; L={L}; features={n_feat}; classes={N_CLASS}",
           f"- pretraining: {len(pre_losses)} epochs masked step+channel reconstruction on "
           f"{len(Xall):,} label-free tracks; masked-MSE {pre_losses[0]:.4f} -> {pre_losses[-1]:.4f}"
           if pre_losses else "- pretraining: (none)",
           f"- **OOF macro-F1 = {macro:.4f}**, top-1 = {top1:.4f} "
           f"(supervised SEQ 0.3205 / tabular ensemble 0.3791)",
           f"- folds={[int(k) for k in fold_ids]}; best fine-tune epochs={[int(b) for b in best_epochs]}",
           "- pretraining label-free (pings only); fine-tune TRAIN labels only; inner-fold early "
           "stopping; CONFLEARN soft_conflict weights", "",
           "## Per-fold", "", "| fold | n | macro-F1 | top-1 |", "|---:|---:|---:|---:|"]
    for r in fold_rows:
        rep.append(f"| {r['fold']} | {r['n']} | {r['macro_f1']} | {r['top1']} |")
    rep += ["", "## Architecture",
            "- Encoder: Conv1d(11->96,k=5)-BN-ReLU -> Conv1d(96->96,k=3)-BN-ReLU -> BiGRU(96->192).",
            "- Pretrain head: Linear(192->11) reconstructs masked steps (masked MSE).",
            "- Fine-tune head: additive attention pooling -> MLP(192->128->18), dropout 0.3.",
            "", "## Caveats",
            "- Pretrained encoders are initialised identically for every fold; only the head and "
            "fine-tune weights differ per fold.",
            "- GPU reduction order can still differ at the last bits; seeds + deterministic flags "
            "are fixed.",
            ""]
    (OUT / "SEQP_report.md").write_text("\n".join(rep))
    p(f"wall clock: {time.time() - t0:.0f}s; artifacts written to {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
