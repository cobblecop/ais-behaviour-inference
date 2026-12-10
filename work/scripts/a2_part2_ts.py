"""A2 part 2: timestamp + track duration audit. Reads ONLY (ship_id, ts)."""
import pyarrow.parquet as pq, pyarrow.compute as pc
import pandas as pd, numpy as np, os

WS = "/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
out=[]
def p(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

def read_cols(path, cols):
    pf = pq.ParquetFile(path)
    parts=[]
    for i in range(pf.num_row_groups):
        parts.append(pf.read_row_group(i, columns=list(cols)))
    import pyarrow as pa
    return pa.concat_tables(parts).to_pandas()

p("## 2. TIMESTAMP AUDIT (column read: ship_id, ts)\n")
res={}
for name,fn in [("train","train_pings.parquet"),("unlabelled","unlabelled_pings.parquet"),("test","test_pings.parquet")]:
    df = read_cols(f"{WS}/{fn}", ["ship_id","ts"])
    ts = df.ts.to_numpy()
    # check dtype & scale
    p(f"\n### {name}  rows={len(df)}")
    p(f"  ts dtype in arrow: int64 ; min={ts.min()} max={ts.max()}")
    p(f"  as unix seconds -> {pd.to_datetime(ts.min(),unit='s')} .. {pd.to_datetime(ts.max(),unit='s')}")
    p(f"  as unix ms would be insane epoch year: {pd.to_datetime(ts.min()//1000,unit='s').year}")
    d = np.diff(np.sort(ts[:100000])) if len(ts)>1 else np.array([0])
    p(f"  sample sorted diff (first 100k): min={d.min()} median={np.median(d)}")
    # per-ship
    g = df.groupby("ship_id")["ts"]
    dur = (g.max()-g.min())
    p(f"  ships={dur.shape[0]}  track_duration_s: min={dur.min()} p10={dur.quantile(.1):.0f} median={dur.median():.0f} p90={dur.quantile(.9):.0f} max={dur.max()}")
    p(f"  track_duration_days: median={dur.median()/86400:.2f} p90={dur.quantile(.9)/86400:.2f} max={dur.max()/86400:.2f}")
    pings_per_ship = g.size()
    p(f"  pings/ship: min={pings_per_ship.min()} median={pings_per_ship.median():.0f} p90={pings_per_ship.quantile(.9):.0f} max={pings_per_ship.max()}")
    res[name]=(ts.min(),ts.max(),dur,pings_per_ship)

p("\n### Cross-split epoch sanity")
for n,(mn,mx,_,_) in res.items():
    p(f"  {n:11s} min={pd.to_datetime(mn,unit='s')}  max={pd.to_datetime(mx,unit='s')}")

open("work/reports/a2_part2_output.txt","w").write("\n".join(out))
