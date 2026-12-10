"""A2 part 4: E1 as-of violation audit. Track windows from pings; side tables vs track start."""
import duckdb
WS="/home/noel/Hack4hack/Hack4Hack - ML Challenge 2"
con = duckdb.connect(); con.execute("PRAGMA threads=6")
out=[]
def p(*a):
    s=" ".join(str(x) for x in a); print(s); out.append(s)

files = {"train":"train_pings.parquet","unlabelled":"unlabelled_pings.parquet","test":"test_pings.parquet"}

p("## 4. E1 AS-OF VIOLATION AUDIT\n")
for name,fn in files.items():
    path=f"{WS}/{fn}"
    p(f"\n### {name}")
    # build per-ship track window
    con.execute(f"""create or replace temp table tw as
      select ship_id, min(ts) as tstart, max(ts) as tend, count(*) as n
      from read_parquet('{path}') group by ship_id""")
    nship = con.execute("select count(*) from tw").fetchone()[0]
    p(f"ships with pings: {nship:,}")

    # port_calls: departure >= track_start OR overlaps track. join on ship.
    # calls for these ships only
    r = con.execute(f"""
      with pc as (
        select c.ship_id, c.port_id,
               epoch(c.arrival)::bigint as arr_s,
               epoch(c.departure)::bigint as dep_s,
               t.tstart, t.tend
        from read_csv_auto('{WS}/port_calls.csv') c
        join tw t using(ship_id)
      )
      select
        count(*) as calls_join,
        sum(case when dep_s >= tstart then 1 else 0 end) as dep_ge_start,
        sum(case when arr_s >= tstart then 1 else 0 end) as arr_ge_start,
        sum(case when arr_s < tend and dep_s > tstart then 1 else 0 end) as overlap_track,
        sum(case when dep_s < tstart then 1 else 0 end) as clean_calls
      from pc""").fetchone()
    p(f"port_calls joined to this split's ships: {r[0]:,}")
    p(f"  departure >= track_start        : {r[1]:,} ({100*r[1]/max(r[0],1):.1f}%)  <- MUST be filtered by E1")
    p(f"  arrival   >= track_start        : {r[2]:,} ({100*r[2]/max(r[0],1):.1f}%)")
    p(f"  call overlaps the track window  : {r[3]:,} ({100*r[3]/max(r[0],1):.1f}%)")
    p(f"  clean (departure < track_start) : {r[4]:,} ({100*r[4]/max(r[0],1):.1f}%)")

    # licences: valid_from after track start  (date compare; valid_from is date)
    r2 = con.execute(f"""
      with l as (
        select l.ship_id, l.sector_id, l.gear, l.valid_from, l.valid_to, t.tstart
        from read_csv_auto('{WS}/licences.csv') l join tw t using(ship_id)
      )
      select count(*),
        sum(case when valid_from::timestamp >= epoch_ms(tstart*1000)::timestamp then 1 else 0 end),
        sum(case when valid_to::timestamp < epoch_ms(tstart*1000)::timestamp then 1 else 0 end)
      from l""").fetchone()
    p(f"licences joined to this split's ships: {r2[0]:,}")
    p(f"  valid_from after track_start    : {r2[1]:,} ({100*r2[1]/max(r2[0],1):.1f}%)  <- E1 must use as-of-at-ping, not track start")
    p(f"  already expired before track    : {r2[2]:,} ({100*r2[2]/max(r2[0],1):.1f}%)")

    # registry_history: date >= track_start
    r3 = con.execute(f"""
      with h as (
        select h.ship_id, h.date, h.field, t.tstart
        from read_csv_auto('{WS}/registry_history.csv') h join tw t using(ship_id)
      )
      select count(*),
        sum(case when date::timestamp >= epoch_ms(tstart*1000)::timestamp then 1 else 0 end)
      from h""").fetchone()
    p(f"registry_history joined: {r3[0]:,}   date >= track_start: {r3[1]:,} ({100*r3[1]/max(r3[0],1):.1f}%)  <- E1 filter required")

con.close()
open("work/reports/a2_part4_output.txt","w").write("\n".join(out))
