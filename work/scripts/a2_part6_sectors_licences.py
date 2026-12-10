#!/usr/bin/env python
"""A2 part 6 — reproduce the two corrected findings (licence dialect buckets + sector coverage).

Reads ONLY feature-side CSVs (sectors.csv, licences.csv) and the pings' lat/lon columns.
NEVER opens train_labels.csv and computes no label statistic (E1-E10 compliant, no-leakage).

Definition used for "in-grid" (matches the A2-FIX review expectation):
  a ping is in-grid iff its (lat, lon) falls inside AT LEAST ONE sector bounding box from
  sectors.csv, using inclusive bounds lat_min <= lat <= lat_max and lon_min <= lon <= lon_max.
  Both regions' sectors are considered (a ping may sit in an AS box on the BB grid's west edge).

Run (from the repo root, with the pinned repo-local env):
  uv run work/scripts/a2_part6_sectors_licences.py
  # or the repo-local interpreter directly:
  .venv/bin/python work/scripts/a2_part6_sectors_licences.py
"""
import re
from pathlib import Path

import duckdb
import pandas as pd

REPO = Path(__file__).resolve().parents[2]  # work/scripts/<this> -> repo root
SECTORS = REPO / "sectors.csv"
LICENCES = REPO / "licences.csv"
SPLITS = [
    ("train", REPO / "train_pings.parquet"),
    ("unlabelled", REPO / "unlabelled_pings.parquet"),
    ("test", REPO / "test_pings.parquet"),
]

print("=" * 78)
print("A2 part 6 — corrected findings (feature-side only, no labels read)")
print("=" * 78)
print(f"repo root: {REPO}")

# ---------------------------------------------------------------- Finding 1
print("\n### Finding 1 — licences.csv sector_id dialects\n")
sec = pd.read_csv(SECTORS, usecols=["sector_id"])
lic = pd.read_csv(LICENCES, usecols=["ship_id", "sector_id", "gear"])
valid = set(sec.sector_id)

present = lic.sector_id.isin(valid)
absent = lic[~present].copy()

AS_DASH = re.compile(r"^AS-\d+-\d+$")
BB_DASH = re.compile(r"^BB-\d+-\d+$")


def bucket(sid: str) -> str:
    if AS_DASH.match(sid):
        return "AS-dash"
    if BB_DASH.match(sid):
        return "BB-dash"
    if sid.startswith("AS"):
        return "AS out-of-grid"
    if sid.startswith("BB"):
        return "BB out-of-grid"
    return "other"


absent["bucket"] = absent.sector_id.map(bucket)

n_total = len(lic)
n_present = int(present.sum())
n_absent = int((~present).sum())
counts = absent.bucket.value_counts()
n_as_dash = int(counts.get("AS-dash", 0))
n_bb_dash = int(counts.get("BB-dash", 0))
n_as_oog = int(counts.get("AS out-of-grid", 0))
n_bb_oog = int(counts.get("BB out-of-grid", 0))

print(f"licence rows total                       : {n_total:,}")
print(f"present verbatim in sectors.csv          : {n_present:,}")
print(f"absent (unresolvable)                    : {n_absent:,}  "
      f"({100 * n_absent / n_total:.2f}%)")
print(f"  breakdown: AS-dash {n_as_dash:,} | BB-dash {n_bb_dash:,} | "
      f"AS out-of-grid {n_as_oog:,} | BB out-of-grid {n_bb_oog:,}")
print(f"  the 'dash' dialect affects BOTH seas: AS-{{n}}-{{m}} {n_as_dash:,}, "
      f"BB-{{n}}-{{m}} {n_bb_dash:,}")

assert n_present == 48314, f"expected 48,314 present, got {n_present}"
assert (n_as_dash, n_bb_dash, n_as_oog, n_bb_oog) == (400, 481, 1611, 2153), (
    f"expected 400/481/1611/2153, got {(n_as_dash, n_bb_dash, n_as_oog, n_bb_oog)}"
)
print("  OK: matches the A2-FIX review's independent recomputation exactly.")

print("\n  gears present in licences.csv:", sorted(lic.gear.unique()),
      "  <- note: label class is 'purse_seining'; explicit map needed in A3")

# ---------------------------------------------------------------- Finding 2
print("\n### Finding 2 — sector grid coverage (in-grid = lat AND lon inside a sector box)\n")
con = duckdb.connect()
con.execute("PRAGMA threads=6")
con.execute(f"create or replace temp view sect as "
            f"select * from read_csv_auto('{SECTORS.as_posix()}')")

print(f"{'split':11s} {'pings':>12s} {'in-grid':>12s} {'in%':>7s} {'out%':>7s}")
results = {}
for name, path in SPLITS:
    row = con.execute(f"""
        select count(*) as tot,
               sum(case when exists(
                     select 1 from sect
                     where p.lat >= sect.lat_min and p.lat <= sect.lat_max
                       and p.lon >= sect.lon_min and p.lon <= sect.lon_max
               ) then 1 else 0 end) as ingrid
        from read_parquet('{path.as_posix()}') p
    """).fetchone()
    tot, ing = int(row[0]), int(row[1])
    results[name] = (tot, ing)
    print(f"{name:11s} {tot:>12,} {ing:>12,} {100*ing/tot:>6.2f}% {100*(1-ing/tot):>6.2f}%")

exp = {"train": 80.81, "unlabelled": 83.75, "test": 83.81}
for name, (tot, ing) in results.items():
    got = 100 * ing / tot
    ok = abs(got - exp[name]) < 0.02
    print(f"  {name:11s} in-grid {got:.2f}%  (review expects ~{exp[name]}%)  "
          f"{'OK' if ok else 'MISMATCH'}")

con.close()

print("\nInterpretation: ~16-19% of pings sit outside every sector box, so any per-sector")
print("aggregate MUST route them to an explicit OUT_OF_GRID bucket rather than dropping them.")
