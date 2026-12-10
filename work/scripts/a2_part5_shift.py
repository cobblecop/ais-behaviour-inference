"""A2 part 5: domain shift, FEATURES ONLY (no labels). Compare AS (train) vs BB (unlabelled+test)."""
import duckdb
WS="/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
con=duckdb.connect(); con.execute("PRAGMA threads=6")
out=[]
def p(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

p("## 5. DOMAIN SHIFT (features only)\n")
# per-ping + per-ship agg tables
con.execute(f"""create or replace temp view as_p as select * from read_parquet('{WS}/train_pings.parquet')""")
con.execute(f"""create or replace temp view bb_p as
  select * from read_parquet('{WS}/unlabelled_pings.parquet')
  union all by name select * from read_parquet('{WS}/test_pings.parquet')""")

p("### per-ping feature means/quantiles")
cols_num=['rssi','wind_speed','wave_height','current_speed','dist_shore_km','depth_m','sog']
for sea,view in [("AS(train)","as_p"),("BB(unl+test)","bb_p")]:
    for c in cols_num:
        r=con.execute(f"""select count({c}), avg({c}), median({c}), quantile_cont({c},0.1), quantile_cont({c},0.9)
                          from {view} where {c} is not null""").fetchone()
        if sea=="AS(train)":
            p(f"\n{c:14s} | split   | n        | mean    | median  | p10     | p90")
        p(f"{c:14s} | {sea:10s} | {r[0]:>8,} | {r[1]:>7.3f} | {r[2]:>7.3f} | {r[3]:>7.3f} | {r[4]:>7.3f}")

# dedup for scale-free stats
p("\n### receiver T/S share and ping rate (deduplicated by ship_id,ts)")
for sea,view in [("AS(train)","as_p"),("BB(unl+test)","bb_p")]:
    tot=con.execute(f"select count(*) from {view}").fetchone()[0]
    ded=con.execute(f"select count(*) from (select distinct ship_id,ts from {view})").fetchone()[0]
    r=con.execute(f"select receiver, count(*) from {view} group by receiver order by 2 desc limit 3").fetchall()
    p(f"  {sea:10s} raw={tot:,} dedup={ded:,} dupe_frac={100*(tot-ded)/tot:.3f}%  receivers={r}")

p("\n### per-ship track statistics")
for sea,view in [("AS(train)","as_p"),("BB(unl+test)","bb_p")]:
    r=con.execute(f"""with s as (select ship_id, count(*) n, max(ts)-min(ts) dur from {view} group by ship_id)
                      select avg(n), median(n), quantile_cont(n,0.9), avg(dur)/(avg(n)-1), median(dur)/(median(n)-1)
                      from s""").fetchone()
    p(f"  {sea:10s} pings/ship mean={r[0]:.1f} median={r[1]:.0f} p90={r[2]:.0f}  mean_gap_s={r[3]:.0f} median_gap_s={r[4]:.0f}")

p("\n### vessel_type / flag priors (from vessels.csv, per split ship set)")
con.execute(f"create or replace temp table split_ids as "
            f"select distinct ship_id, 'train' as split from read_parquet('{WS}/train_pings.parquet') "
            f"union all select distinct ship_id,'unlabelled' from read_parquet('{WS}/unlabelled_pings.parquet') "
            f"union all select distinct ship_id,'test' from read_parquet('{WS}/test_pings.parquet')")
r=con.execute(f"""select si.split, v.vessel_type, count(*) c
                  from split_ids si join read_csv_auto('{WS}/vessels.csv') v using(ship_id)
                  group by 1,2 order by 1,3 desc""").fetchall()
from collections import defaultdict
d=defaultdict(dict)
for sp,vt,c in r: d[vt][sp]=c
sp_tot={sp:sum(x.get(sp,0) for x in d.values()) for sp in ['train','unlabelled','test']}
p(f"{'vessel_type':10s} | " + " | ".join(f"{sp:>10s}" for sp in ['train','unlabelled','test']))
for vt in sorted(d):
    p(f"{vt:10s} | " + " | ".join(f"{100*d[vt].get(sp,0)/sp_tot[sp]:9.2f}%" for sp in ['train','unlabelled','test']))

# flag
r=con.execute(f"""select si.split, v.flag, count(*) c from split_ids si join read_csv_auto('{WS}/vessels.csv') v using(ship_id)
                  group by 1,2""").fetchall()
from collections import Counter
byflag=defaultdict(Counter)
for sp,f,c in r: byflag[f][sp]=c
p(f"\ntop flags as share of split:")
top=[f for f,_ in sorted(byflag.items(), key=lambda kv:-sum(kv[1].values()))[:8]]
p(f"{'flag':6s} | " + " | ".join(f"{sp:>10s}" for sp in ['train','unlabelled','test']))
for f in top:
    p(f"{f:6s} | " + " | ".join(f"{100*byflag[f].get(sp,0)/sp_tot[sp]:9.2f}%" for sp in ['train','unlabelled','test']))

con.close()
open("work/reports/a2_part5_output.txt","w").write("\n".join(out))
