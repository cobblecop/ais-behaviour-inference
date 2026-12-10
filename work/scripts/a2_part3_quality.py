"""A2 part 3: ping quality (missing, sentinels, dupes) + part 5 domain shift. duckdb over parquet."""
import duckdb, os
WS="/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
con = duckdb.connect()
con.execute("PRAGMA threads=6")

files = {"train":"train_pings.parquet","unlabelled":"unlabelled_pings.parquet","test":"test_pings.parquet"}
cols = None
out=[]
def p(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

p("## 3. PING QUALITY\n")
for name,fn in files.items():
    path=f"{WS}/{fn}"
    n = con.execute(f"select count(*) from read_parquet('{path}')").fetchone()[0]
    p(f"\n### {name}  rows={n:,}")
    # missing per column
    if cols is None:
        cols=[r[0] for r in con.execute(f"describe select * from read_parquet('{path}')").fetchall()]
    sel = ", ".join(f"sum(case when {c} is null then 1 else 0 end) as \"{c}\"" for c in cols)
    miss = con.execute(f"select {sel} from read_parquet('{path}')").fetchone()
    m = {c:int(v) for c,v in zip(cols,miss) if v}
    p("nulls: " + (", ".join(f"{k}={v:,} ({100*v/n:.2f}%)" for k,v in m.items()) if m else "NONE"))
    # sentinels
    srow = con.execute(f"""select
      sum(case when heading=511 then 1 else 0 end),
      sum(case when rot=-128 then 1 else 0 end),
      sum(case when nav_status=15 then 1 else 0 end),
      sum(case when heading=511 and rot=-128 and nav_status=15 then 1 else 0 end)
      from read_parquet('{path}')""").fetchone()
    p(f"sentinels: heading=511 {srow[0]:,} ({100*srow[0]/n:.2f}%)  rot=-128 {srow[1]:,} ({100*srow[1]/n:.2f}%)  nav_status=15 {srow[2]:,} ({100*srow[2]/n:.2f}%)  all3 {srow[3]:,}")
    # duplicates
    d = con.execute(f"""select count(*) - count(distinct (ship_id, ts)) from read_parquet('{path}')""").fetchone()[0]
    p(f"exact (ship_id,ts) duplicate rows = {d:,} ({100*d/n:.2f}%)")
    # sog sanity / range
    r = con.execute(f"select min(sog),max(sog),min(lat),max(lat),min(lon),max(lon),min(rssi),max(rssi) from read_parquet('{path}')").fetchone()
    p(f"ranges: sog[{r[0]:.2f},{r[1]:.2f}] lat[{r[2]:.2f},{r[3]:.2f}] lon[{r[4]:.2f},{r[5]:.2f}] rssi[{r[6]:.1f},{r[7]:.1f}]")

con.close()
open("work/reports/a2_part3_output.txt","w").write("\n".join(out))
