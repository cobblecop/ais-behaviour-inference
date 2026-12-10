"""A2 audit part 1: static tables + key coverage. Read-only."""
import sys, json
import pandas as pd

WS = "/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"

def load(name, **kw):
    return pd.read_csv(f"{WS}/{name}", **kw)

out = []
def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); out.append(s)

tables = ["vessels.csv","registry_history.csv","port_calls.csv","licences.csv",
          "ports.csv","protected_zones.csv","sectors.csv","sample_submission.csv"]

p("## 1. STATIC TABLE AUDIT\n")
info = {}
for t in tables:
    df = load(t)
    info[t] = df
    p(f"\n### {t}")
    p(f"rows={len(df)}  cols={len(df.columns)}")
    p("columns: " + ", ".join(f"{c}:{df[c].dtype}" for c in df.columns))
    nn = df.isna().sum()
    nulls = {c:int(v) for c,v in nn.items() if v>0}
    p(f"nulls: {nulls if nulls else 'none'}")
    for c in df.columns:
        nu = df[c].nunique(dropna=True)
        p(f"  unique[{c}] = {nu}")

# ship_id sets from pings metadata (ship_id column only) -- NOT labels
import pyarrow.parquet as pq
def ship_ids(path):
    pf = pq.ParquetFile(path)
    s = set()
    for i in range(pf.num_row_groups):
        t = pf.read_row_group(i, columns=["ship_id"])
        s |= set(t.column("ship_id").to_pylist())
    return s

idtr = ship_ids(f"{WS}/train_pings.parquet")
idun = ship_ids(f"{WS}/unlabelled_pings.parquet")
idte = ship_ids(f"{WS}/test_pings.parquet")

p("\n## Ship-set sizes and disjointness\n")
p(f"train ship_ids      = {len(idtr)}")
p(f"unlabelled ship_ids = {len(idun)}")
p(f"test ship_ids       = {len(idte)}")
p(f"train ∩ unlabelled  = {len(idtr & idun)}")
p(f"train ∩ test        = {len(idtr & idte)}")
p(f"unlabelled ∩ test   = {len(idun & idte)}")
p(f"union               = {len(idtr | idun | idte)}")

v = info["vessels.csv"]
vships = set(v["ship_id"])
p("\n## vessels.csv coverage\n")
for nm, ids in [("train",idtr),("unlabelled",idun),("test",idte),("ALL", idtr|idun|idte)]:
    missing = ids - vships
    p(f"{nm:11s} ships={len(ids):6d}  in vessels={len(ids & vships):6d}  MISSING={len(missing)}")
p(f"vessels.csv ships not in any ping split = {len(vships - (idtr|idun|idte))}")

# other tables ship coverage
p("\n## Side-table ship coverage (of all 65,000 ships)\n")
allids = idtr|idun|idte
for t in ["registry_history.csv","port_calls.csv","licences.csv"]:
    df = info[t]
    s = set(df["ship_id"])
    p(f"{t:24s} distinct ships={len(s):6d}  overlap_all_splits={len(s & allids):6d}  outside={len(s - allids)}")

# port/sector/zone referential checks
p("\n## Referential integrity\n")
pids = set(info["ports.csv"]["port_id"])
p(f"port_calls.port_id distinct={info['port_calls.csv']['port_id'].nunique()} all in ports.csv? {set(info['port_calls.csv']['port_id']) <= pids}")
sids = set(info["sectors.csv"]["sector_id"])
lic = info["licences.csv"]
p(f"licences.sector_id distinct={lic['sector_id'].nunique()} all in sectors.csv? {set(lic['sector_id']) <= sids}")
p(f"licences.gear values: {sorted(lic['gear'].unique())}")
p(f"ports region values: {sorted(info['ports.csv']['region'].unique())}")
p(f"ports kind values: {sorted(info['ports.csv']['kind'].unique())}")
p(f"registry_history.field values: {sorted(info['registry_history.csv']['field'].unique())}")
p(f"vessels.vessel_type values: {sorted(info['vessels.csv']['vessel_type'].unique())}")
p(f"sectors regions: {sorted(info['sectors.csv']['region'].unique())}")
p(f"protected_zones regions/ids: {sorted(info['protected_zones.csv']['region'].unique())} / {sorted(info['protected_zones.csv']['zone_id'].unique())}")
p(f"sample_submission labels distinct: {info['sample_submission.csv']['label'].nunique()} -> {sorted(info['sample_submission.csv']['label'].unique())}")

open("work/reports/a2_part1_output.txt","w").write("\n".join(out))
