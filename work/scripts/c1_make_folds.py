#!/usr/bin/env python
"""C1 - Spatial / environmental OOD cross-validation fold design.

Builds the reusable CV fold assignment for the DarkFleet task:
- PRIMARY outer CV: StratifiedGroupKFold(5, shuffle, seed 20261210) with groups = encounter
  (and owner) connected components, stratified by the TRAIN label FOR FOLD ASSIGNMENT ONLY.
- SECONDARY OOD splits: leave-one-region-out (geographic/environmental clusters) and a
  temporal holdout (train < 2026-08-10, valid 2026-08-10..2026-08-30).

INPUTS (label-free only):
- work/reports/b4_episodes_full.csv  (LABEL-FREE reusable encounter table; NEVER the
  diagnostic label-tagged file `b4_episodes_diagnostic_full.csv`).
- vessels.csv  (owner_id -> registry metadata, not a label).
- train_pings.parquet  (label-free per-ship geo/env summaries for region clustering).
- train_labels.csv  (ONLY to stratify the train fold assignment -> W-C1-1 waiver).

OUTPUTS (under work/reports/):
- c1_folds_primary.csv       ship_id,fold,split_type          (NO label column)
- c1_folds_region.csv        ship_id,fold,split_type          (NO label column)
- c1_folds_temporal.csv      ship_id,fold,split_type          (NO label column)
- c1_output.txt              raw audit (component sizes, per-fold class counts, checks)

LABEL RULE: labels stratify train folds only. No label statistic is exported to any fold file,
feature, model, or test path. W-C1-1 covers this.

Usage:  uv run work/scripts/c1_make_folds.py [--cap 100] [--n-splits 5]
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[2]
EPISODES = ROOT / "work" / "reports" / "b4_episodes_full.csv"
VESSELS = ROOT / "vessels.csv"
PINGS = ROOT / "train_pings.parquet"
LABELS = ROOT / "train_labels.csv"
OUT_DIR = ROOT / "work" / "reports"

SEED = 20261210  # project seed (never 42)
DEFAULT_CAP = 100
REGION_K = 5
TEMPORAL_CUT = "2026-08-10"        # UTC
TEMPORAL_END = "2026-08-30"


# --------------------------------------------------------------------------- graph helpers
class UnionFind:
    def __init__(self):
        self.parent: dict[str, str] = {}

    def find(self, x):
        self.parent.setdefault(x, x)
        root = x
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[x] != root:
            self.parent[x], x = root, self.parent[x]
        return root

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            # deterministic root choice to keep labels stable across runs
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def load_label_free_episodes(thr_km: float) -> pd.DataFrame:
    ep = pd.read_csv(EPISODES)
    # assert the reusable table is genuinely label-free (B4-FIX requirement)
    bad = [c for c in ep.columns if c in ("a_label", "b_label", "a_pair_lab",
                                          "b_pair_lab", "pair_class")]
    assert not bad, f"refusing to use label-tagged episode file; found {bad}"
    return ep[ep.min_dist_km <= thr_km].copy()


def build_components(ep: pd.DataFrame, vessels: pd.DataFrame, cap: int, train_ships: set):
    """Union all encountering pairs (train ships only); then union owner groups of TRAIN ships
    where the merged component stays <= cap.

    Every train ship is pre-registered as a singleton node so component sizes are counted
    correctly (singletons that are not yet in any encounter still count toward a would-be merge).

    Returns (component_id_by_ship, info dict, sizes_map). Only train ships are nodes.
    """
    from collections import Counter
    uf = UnionFind()
    # pre-register every train ship as a singleton component
    for s in train_ships:
        uf.find(s)
    # encounter edges among train ships
    for a, b in zip(ep.a_ship, ep.b_ship):
        if a in train_ships and b in train_ships:
            uf.union(a, b)

    # owner grouping: among TRAIN ships only, union ships sharing owner_id when <= cap
    owner = vessels.set_index("ship_id")["owner_id"].to_dict()
    by_owner: dict[str, list[str]] = {}
    for sid, ow in owner.items():
        if pd.notna(ow) and sid in train_ships:
            by_owner.setdefault(ow, []).append(sid)

    def comp_sizes():
        roots = {n: uf.find(n) for n in uf.parent}
        cnt = Counter(roots.values())
        return cnt, roots

    owner_applied, owner_skipped = 0, 0
    for ow in sorted(by_owner):
        ships = sorted(by_owner[ow])
        if len(ships) < 2:
            continue
        cnt, _ = comp_sizes()
        touched = {uf.find(s) for s in ships}          # distinct current components
        projected = sum(cnt[r] for r in touched)        # size if merged
        if projected <= cap:
            base = ships[0]
            for s in ships[1:]:
                uf.union(base, s)
            owner_applied += 1
        else:
            owner_skipped += 1

    # assign component ids deterministically (sorted ship order -> sorted root order)
    roots = {n: uf.find(n) for n in uf.parent}
    comp_ids = {}
    comp_of_ship = {}
    for s in sorted(roots):
        r = roots[s]
        if r not in comp_ids:
            comp_ids[r] = len(comp_ids)
        comp_of_ship[s] = comp_ids[r]

    sizes_map = Counter(comp_of_ship.values())
    big = {c: n for c, n in sizes_map.items() if n > cap}
    info = dict(n_nodes=len(comp_of_ship), n_components=len(comp_ids),
                n_owner_applied=owner_applied, n_owner_skipped=owner_skipped,
                max_component=max(sizes_map.values()) if sizes_map else 0,
                n_over_cap=len(big))
    return comp_of_ship, info, sizes_map


def build_components_forced_owner(ep: pd.DataFrame, vessels: pd.DataFrame, train_ships: set):
    """Sensitivity variant: force ALL owner-mates into one component (NO cap on owner merges).

    Every train ship is pre-registered as a singleton; encounter edges are unioned, then every
    owner group of TRAIN ships is unioned in full (no size cap). This guarantees no owner spans
    folds, at the cost of possibly large components / fewer effective groups.

    Returns (component_id_by_ship, info dict, sizes_map).
    """
    from collections import Counter
    uf = UnionFind()
    for s in train_ships:
        uf.find(s)
    for a, b in zip(ep.a_ship, ep.b_ship):
        if a in train_ships and b in train_ships:
            uf.union(a, b)
    owner = vessels.set_index("ship_id")["owner_id"].to_dict()
    by_owner: dict[str, list[str]] = {}
    for sid, ow in owner.items():
        if pd.notna(ow) and sid in train_ships:
            by_owner.setdefault(ow, []).append(sid)
    for ow in sorted(by_owner):
        ships = sorted(by_owner[ow])
        if len(ships) < 2:
            continue
        base = ships[0]
        for s in ships[1:]:
            uf.union(base, s)
    roots = {n: uf.find(n) for n in uf.parent}
    comp_ids, comp_of_ship = {}, {}
    for s in sorted(roots):
        r = roots[s]
        if r not in comp_ids:
            comp_ids[r] = len(comp_ids)
        comp_of_ship[s] = comp_ids[r]
    sizes_map = Counter(comp_of_ship.values())
    info = dict(n_nodes=len(comp_of_ship), n_components=len(comp_ids),
                max_component=max(sizes_map.values()) if sizes_map else 0,
                n_over_cap=sum(1 for n in sizes_map.values() if n > 100))
    return comp_of_ship, info, sizes_map


def pair_level_fallback(components_ship, ep, cap):
    """For components over cap, split them at pair level so no fold is swallowed.

    We keep each actual encountering PAIR together but allow a giant component to be distributed
    across folds by giving each pair its own group keyed by a deterministic hash of the pair,
    while singleton/other ships keep their component id. Documented in the report.
    """
    from collections import Counter
    sizes_map = Counter(components_ship.values())
    over = {c for c, n in sizes_map.items() if n > cap}
    if not over:
        return components_ship, 0
    group_of_ship = dict(components_ship)
    # ships in oversized components get a per-pair group; we union them with partners below
    ship_in_over = {s for s, c in components_ship.items() if c in over}
    # build small union-find limited to over-cap ships, unioning only true pairs
    uf = UnionFind()
    for s in ship_in_over:
        uf.find(s)
    for a, b in zip(ep.a_ship, ep.b_ship):
        if a in ship_in_over and b in ship_in_over:
            uf.union(a, b)
    # assign group keys: "P:<root>" for over-cap ships
    for s in ship_in_over:
        group_of_ship[s] = f"P:{uf.find(s)}"
    return group_of_ship, len(over)


# --------------------------------------------------------------------------- audits
def per_fold_class_counts(ship_ids, fold_of_ship, labels):
    df = pd.DataFrame({"ship_id": list(ship_ids)})
    df["fold"] = df.ship_id.map(fold_of_ship)
    df = df.merge(labels, on="ship_id", how="left")
    ct = pd.crosstab(df.label, df.fold)
    return ct


def check_no_pair_split(ep, fold_of_ship):
    a = ep.a_ship.map(fold_of_ship)
    b = ep.b_ship.map(fold_of_ship)
    ok = (a == b) | a.isna() | b.isna()
    n_bad = int((~ok).sum())
    return n_bad


def check_no_owner_split(fold_of_ship, vessels):
    vt = vessels[["ship_id", "owner_id"]].dropna()
    vt = vt.assign(fold=vt.ship_id.map(fold_of_ship)).dropna(subset=["fold"])
    g = vt.groupby("owner_id")["fold"].nunique()
    n_multi = int((g > 1).sum())
    return n_multi, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cap", type=int, default=DEFAULT_CAP)
    ap.add_argument("--n-splits", type=int, default=5)
    ap.add_argument("--episode-thr", type=float, default=1.0, help="km threshold for edges")
    args = ap.parse_args()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    lines = []
    def p(s=""):
        print(s); lines.append(str(s))

    p("=" * 78)
    p("C1 - OOD validation fold design   (labels used ONLY to stratify train folds)")
    p("=" * 78)
    p(f"params: n_splits={args.n_splits} cap={args.cap} episode_thr={args.episode_thr}km "
      f"seed={SEED}")

    labels = pd.read_csv(LABELS)                     # fold stratification ONLY
    vessels = pd.read_csv(VESSELS)
    ep = load_label_free_episodes(args.episode_thr)  # LABEL-FREE episodes
    p(f"label-free episodes (<= {args.episode_thr} km): {len(ep):,}  "
      f"encountered ships={len(set(ep.a_ship)|set(ep.b_ship)):,}")

    all_ships = sorted(labels.ship_id.unique())
    p(f"train ships: {len(all_ships):,}")

    # ---- encounter + owner components ----
    train_set = set(all_ships)
    comp_of_ship, info, sizes_map = build_components(ep, vessels, args.cap, train_set)
    p("\n" + "=" * 78)
    p("ENCOUNTER/OWNER COMPONENTS")
    p("=" * 78)
    p(f"  nodes (ships in any component): {info['n_nodes']:,}")
    p(f"  components: {info['n_components']:,}   max size: {info['max_component']:,}   "
      f"over cap({args.cap}): {info['n_over_cap']}")
    p(f"  owner links applied: {info['n_owner_applied']:,}   skipped(over cap): "
      f"{info['n_owner_skipped']:,}")
    size_hist = pd.Series(list(sizes_map.values())).value_counts().sort_index()
    p("  component-size histogram (size:count): " +
      ", ".join(f"{int(k)}:{int(v)}" for k, v in size_hist.items()))

    # ---- pair-level fallback for oversized components ----
    group_of_ship, n_over_cap = pair_level_fallback(comp_of_ship, ep, args.cap)
    if n_over_cap:
        p(f"  PAIR-LEVEL FALLBACK applied to {n_over_cap} oversized component(s)")
    else:
        p("  no component exceeded the cap; no pair-level fallback needed")

    # every train ship must have a group id; label-only ships -> own singleton group
    for s in all_ships:
        group_of_ship.setdefault(s, f"S:{s}")

    # ---- primary StratifiedGroupKFold ----
    y = labels.set_index("ship_id").loc[all_ships, "label"].values
    groups = np.array([group_of_ship[s] for s in all_ships])
    n_splits = args.n_splits
    fallback_used = "none"

    def run_sgkf(nsplit):
        sgkf = StratifiedGroupKFold(n_splits=nsplit, shuffle=True, random_state=SEED)
        fold_of = {}
        for f, (_tr, va) in enumerate(sgkf.split(np.zeros(len(all_ships)), y, groups)):
            for i in va:
                fold_of[all_ships[i]] = f
        return fold_of

    fold_of = run_sgkf(n_splits)
    ct = per_fold_class_counts(all_ships, fold_of, labels)
    min_per_fold = ct.min(axis=1)
    rare = min_per_fold[min_per_fold < 8]
    if len(rare) > 0:
        p(f"\n  {len(rare)} class(es) have <8 in some fold at n_splits={n_splits}: "
          f"{rare.to_dict()}")
        p("  switching to 3 folds (logged fallback)")
        n_splits = 3
        fallback_used = "3-fold (rare class <8 per fold at 5)"
        fold_of = run_sgkf(n_splits)
        ct = per_fold_class_counts(all_ships, fold_of, labels)
        min_per_fold = ct.min(axis=1)
        rare = min_per_fold[min_per_fold < 8]
        if len(rare) > 0:
            p(f"  still <8 after 3-fold for: {rare.to_dict()} -> documenting, keeping 3-fold")
        fallback_used = "3-fold (rare class <8 per fold at 5)"

    # ---- audits ----
    p("\n" + "=" * 78)
    p(f"PRIMARY OUTER CV: StratifiedGroupKFold(n_splits={n_splits}, seed={SEED})  "
      f"fallback={fallback_used}")
    p("=" * 78)
    p("per-fold class counts:")
    p(ct.to_string())
    p("\nper-fold ship totals:")
    foldtot = pd.Series(fold_of).value_counts().sort_index()
    p(foldtot.to_string())
    p(f"\nmin class-per-fold = {int(ct.values.min())}   classes<8 in a fold = "
      f"{int((ct.min(axis=1) < 8).sum())}")

    n_bad = check_no_pair_split(ep, fold_of)
    p(f"\nencounter pairs split across folds: {n_bad}  "
      f"{'OK' if n_bad == 0 else '*** VIOLATION ***'}")
    n_multi, owner_counts = check_no_owner_split(fold_of, vessels)
    p(f"owners spanning >1 fold: {n_multi} / {len(owner_counts):,} "
      f"(expected 0 after owner grouping; exceptions documented)")
    p(f"ship set partition: {'OK' if set(fold_of) == set(all_ships) else 'MISMATCH'}")

    # ---- write primary fold file (ship_id, fold, split_type ONLY) ----
    prim = pd.DataFrame({"ship_id": all_ships,
                         "fold": [fold_of[s] for s in all_ships],
                         "split_type": "primary_sgkf"})
    prim = prim.sort_values("ship_id").reset_index(drop=True)
    prim.to_csv(OUT_DIR / "c1_folds_primary.csv", index=False)

    # ---- owner-fold leakage GUARD (label-free; E2 must consult this) ----
    # list every ship whose owner_id spans >1 fold so E2 can forbid owner-derived features
    # (owner fleet size, owner mean reg changes, owner type entropy, shell-owner flags) for them.
    vt = vessels[["ship_id", "owner_id"]].dropna().copy()
    vt["fold"] = vt.ship_id.map(fold_of)
    vt = vt.dropna(subset=["fold"])
    span = vt.groupby("owner_id")["fold"].nunique()
    multi_owners = sorted(span[span > 1].index)
    guard = vt[vt.owner_id.isin(multi_owners)][["ship_id", "owner_id", "fold"]].copy()
    guard = guard.sort_values(["owner_id", "ship_id"]).reset_index(drop=True)
    guard["fold"] = guard["fold"].astype(int)
    guard.to_csv(OUT_DIR / "c1_owner_fold_guard.csv", index=False)
    p(f"\nowner-fold GUARD: {len(multi_owners):,} multi-fold owners, "
      f"{len(guard):,} ships -> c1_owner_fold_guard.csv (owner-derived features forbidden)")

    p(f"\nwrote c1_folds_primary.csv  rows={len(prim):,}  "
      f"cols={list(prim.columns)}")

    # ---- sensitivity variant: forced-owner grouping (no cap on owner merges) ----
    p("\n" + "=" * 78)
    p("SENSITIVITY VARIANT: FORCED-OWNER folds (all owner-mates in one fold, no owner cap)")
    p("=" * 78)
    ofo_comp, ofo_info, ofo_sizes = build_components_forced_owner(ep, vessels, train_set)
    ofo_groups = np.array([ofo_comp[s] for s in all_ships])
    p(f"  components: {ofo_info['n_components']:,}   max size: {ofo_info['max_component']:,}   "
      f"components>100: {ofo_info['n_over_cap']}")
    ofo_size_hist = pd.Series(list(ofo_sizes.values())).value_counts().sort_index()
    p("  size histogram (size:count): " + ", ".join(f"{int(k)}:{int(v)}" for k, v in ofo_size_hist.items()
                                                     if k >= 50) + " ...")
    # fit forced-owner folds with the same SGKF settings/seed
    ofo_fold_of = {}
    ofo_nsplits = n_splits
    try:
        sgkf2 = StratifiedGroupKFold(n_splits=ofo_nsplits, shuffle=True, random_state=SEED)
        for f, (_tr, va) in enumerate(sgkf2.split(np.zeros(len(all_ships)), y, ofo_groups)):
            for i in va:
                ofo_fold_of[all_ships[i]] = f
    except ValueError as e:
        p(f"  NOTE: forced-owner SGKF failed ({e}); falling back to 3 folds")
        ofo_nsplits = 3
        sgkf2 = StratifiedGroupKFold(n_splits=ofo_nsplits, shuffle=True, random_state=SEED)
        for f, (_tr, va) in enumerate(sgkf2.split(np.zeros(len(all_ships)), y, ofo_groups)):
            for i in va:
                ofo_fold_of[all_ships[i]] = f
    ofo_ct = per_fold_class_counts(all_ships, ofo_fold_of, labels)
    p(f"\n  forced-owner per-fold class counts (n_splits={ofo_nsplits}):")
    p(ofo_ct.to_string())
    ofo_foldtot = pd.Series(ofo_fold_of).value_counts().sort_index()
    p("\n  per-fold ship totals: " + ", ".join(f"f{int(k)}:{int(v)}" for k, v in ofo_foldtot.items()))
    ofo_min = int(ofo_ct.values.min())
    ofo_bad_classes = [str(c) for c in ofo_ct.index if (ofo_ct.loc[c] < 8).any()]
    p(f"\n  min class-per-fold = {ofo_min}   classes<8 in a fold = {len(ofo_bad_classes)}"
      + (f" -> {ofo_bad_classes}" if ofo_bad_classes else ""))
    ofo_nbad = check_no_pair_split(ep, ofo_fold_of)
    ofo_nmulti, ofo_ownerc = check_no_owner_split(ofo_fold_of, vessels)
    p(f"  encounter pairs split: {ofo_nbad}   owners spanning >1 fold: {ofo_nmulti} "
      f"(forced-owner => should be 0)")
    p(f"  partition: {'OK' if set(ofo_fold_of) == set(all_ships) else 'MISMATCH'}")
    ofo = pd.DataFrame({"ship_id": all_ships,
                        "fold": [ofo_fold_of[s] for s in all_ships],
                        "split_type": "primary_forcedowner"})
    ofo = ofo.sort_values("ship_id").reset_index(drop=True)
    ofo.to_csv(OUT_DIR / "c1_folds_primary_forcedowner.csv", index=False)
    if ofo_min >= 8 and ofo_nbad == 0:
        p("  VERDICT: forced-owner variant is SAFE (all classes >=8/fold, no pair split) -> "
          "E2 may use it when owner-derived features matter.")
    else:
        p("  VERDICT: forced-owner variant has an unsafe fold/class - E2 should keep the capped "
          "primary folds and mask owner features via the guard instead.")
    p(f"  wrote c1_folds_primary_forcedowner.csv  rows={len(ofo):,}")

    # ---- secondary: leave-one-region-out ----
    p("\n" + "=" * 78)
    p(f"SECONDARY OOD: leave-one-region-out (KMeans k={REGION_K} on label-free geo/env)")
    p("=" * 78)
    con = duckdb.connect(); con.execute("PRAGMA threads=6")
    # circular current direction: mean of sin/cos (a linear mean of degrees is meaningless
    # across the 0/360 wrap). This is a label-free environmental feature used ONLY for
    # region fold assignment.
    geo = con.execute(f"""
      SELECT ship_id, avg(lat) lat_mean, avg(lon) lon_mean, avg(depth_m) depth_mean,
             avg(dist_shore_km) dshore_mean,
             avg(sin(radians(current_dir))) cur_dir_sin,
             avg(cos(radians(current_dir))) cur_dir_cos
      FROM '{PINGS}' GROUP BY ship_id ORDER BY ship_id
    """).fetchdf()
    con.close()
    geo = geo.set_index("ship_id").loc[all_ships].reset_index()
    # normalise features (label-free only); lat/lon used ONLY for assignment
    feats = ["lat_mean", "lon_mean", "depth_mean", "dshore_mean", "cur_dir_sin", "cur_dir_cos"]
    X = geo[feats].fillna(geo[feats].median()).values
    X = (X - X.mean(0)) / (X.std(0) + 1e-9)
    km = KMeans(n_clusters=REGION_K, n_init=10, random_state=SEED)
    region = km.fit_predict(X)
    region_of_ship = dict(zip(geo.ship_id, region))
    region_counts = pd.Series(region).value_counts().sort_index()
    p("cluster ship counts: " + ", ".join(f"c{k}:{int(v)}" for k, v in region_counts.items()))
    reg = pd.DataFrame({"ship_id": all_ships,
                        "fold": [region_of_ship[s] for s in all_ships],
                        "split_type": f"loo_region_k{REGION_K}"})
    reg = reg.sort_values("ship_id").reset_index(drop=True)
    reg.to_csv(OUT_DIR / "c1_folds_region.csv", index=False)
    # region balance vs primary: cross-tab
    p("\nregion x primary-fold ship counts (sanity, not enforced):")
    p(pd.crosstab(reg.fold, prim.fold).to_string())
    # encounter pairs split by region split (diagnostic only: geography may split pairs)
    n_bad_region = check_no_pair_split(ep, dict(zip(reg.ship_id, reg.fold)))
    p(f"\nNOTE: leave-one-region-out intentionally MAY split encounter pairs across regions "
      f"(pairs split = {n_bad_region}); it is an OOD stress test, not the grouped CV.")
    p(f"wrote c1_folds_region.csv  rows={len(reg):,}")

    # ---- secondary: temporal holdout ----
    p("\n" + "=" * 78)
    p(f"SECONDARY OOD: temporal holdout (train < {TEMPORAL_CUT}, valid {TEMPORAL_CUT}..{TEMPORAL_END})")
    p("=" * 78)
    con = duckdb.connect(); con.execute("PRAGMA threads=6")
    span = con.execute(f"SELECT ship_id, min(ts) t0, max(ts) t1 FROM '{PINGS}' GROUP BY 1").fetchdf()
    con.close()
    cut = pd.Timestamp(TEMPORAL_CUT, tz="UTC").timestamp()
    end = pd.Timestamp(TEMPORAL_END, tz="UTC").timestamp()
    span = span.set_index("ship_id").loc[all_ships].reset_index()
    tmid = (span.t0 + span.t1) / 2.0
    # a ship is VALID if its track midpoint falls in the holdout window, else TRAIN. Folds:
    # 0 = train(<cut), 1 = valid(cut..end). Ships straddling both get placed by midpoint.
    tmp_fold = np.where((tmid >= cut) & (tmid <= end), 1, 0)
    tmp = pd.DataFrame({"ship_id": all_ships, "fold": tmp_fold, "split_type": "temporal_holdout"})
    tmp = tmp.sort_values("ship_id").reset_index(drop=True)
    tmp.to_csv(OUT_DIR / "c1_folds_temporal.csv", index=False)
    tc = tmp.fold.value_counts().sort_index()
    p("temporal fold ship counts: " + ", ".join(f"{int(k)}:{int(v)}" for k, v in tc.items()))
    p("  (0 = train < %s, 1 = valid %s..%s, by track midpoint)" % (TEMPORAL_CUT, TEMPORAL_CUT, TEMPORAL_END))
    n_bad_tmp = check_no_pair_split(ep, dict(zip(tmp.ship_id, tmp.fold)))
    p(f"  NOTE: temporal holdout may split pairs by time (pairs split = {n_bad_tmp})")
    p(f"wrote c1_folds_temporal.csv  rows={len(tmp):,}")

    # ---- fold-file label-safety assertion ----
    for fn in ("c1_folds_primary.csv", "c1_folds_region.csv", "c1_folds_temporal.csv"):
        cols = pd.read_csv(OUT_DIR / fn, nrows=0).columns.tolist()
        assert cols == ["ship_id", "fold", "split_type"], f"{fn} has unexpected cols {cols}"
    gcols = pd.read_csv(OUT_DIR / "c1_owner_fold_guard.csv", nrows=0).columns.tolist()
    assert gcols == ["ship_id", "owner_id", "fold"], f"guard has unexpected cols {gcols}"
    fcols = pd.read_csv(OUT_DIR / "c1_folds_primary_forcedowner.csv", nrows=0).columns.tolist()
    assert fcols == ["ship_id", "fold", "split_type"], f"forced-owner has unexpected cols {fcols}"
    p("\nfold-file schema check: 3 fold files = [ship_id, fold, split_type]; "
      "guard = [ship_id, owner_id, fold] (all NO label column) OK")

    p("\nNOTE: labels were used ONLY to stratify the primary train folds (W-C1-1). No label "
      "statistic is written to any fold file, feature, model, or test path.")
    out = OUT_DIR / "c1_output.txt"
    out.write_text("\n".join(lines))
    print(f"\nwrote {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
