#!/usr/bin/env python
"""A3-UNBLOCK — runnable check that the strict UTC registry as-of rule yields 84/21/24.

This applies the DOCUMENTED pandas Series expression to the real data:

    pd.to_datetime(ts, unit='s', utc=True).dt.normalize()

and asserts the strict-rule exclusions are train 84 / unlabelled 21 / test 24
(of which 2 / 0 / 0 are same-day and 82 / 21 / 24 are later-day), and the loose rule
excludes 82 / 21 / 24.

It reads ONLY:
  - registry_history.csv  (feature-side side table)
  - train/unlabelled/test_pings.parquet, column `ship_id` + `ts` only
NEVER opens train_labels.csv and computes no label statistic (E1-E10 compliant).

Strict rule (UTC calendar days):
    keep a registry change iff  CAST(date AS DATE) < date_utc_of(track_start)
Loose rule:
    keep iff  date (at midnight) < track_start_timestamp   -> same-day INCLUDED

Run (from repo root, pinned env):
  uv run work/scripts/check_utc_date_boundary.py
  # or: .venv/bin/python work/scripts/check_utc_date_boundary.py
"""
import sys
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

REPO = Path(__file__).resolve().parents[2]

SPLITS = [
    ("train", REPO / "train_pings.parquet"),
    ("unlabelled", REPO / "unlabelled_pings.parquet"),
    ("test", REPO / "test_pings.parquet"),
]

EXPECTED_STRICT = {"train": 84, "unlabelled": 21, "test": 24}
EXPECTED_SAMEDAY = {"train": 2, "unlabelled": 0, "test": 0}
EXPECTED_LATER = {"train": 82, "unlabelled": 21, "test": 24}
EXPECTED_LOOSE = {"train": 82, "unlabelled": 21, "test": 24}


def track_starts(path: Path) -> pd.DataFrame:
    """Per-ship (ship_id, min ts). Reads ONLY ship_id and ts."""
    pf = pq.ParquetFile(path)
    frames = [
        pf.read_row_group(i, columns=["ship_id", "ts"]).to_pandas()
        for i in range(pf.num_row_groups)
    ]
    df = pd.concat(frames, ignore_index=True)
    return df.groupby("ship_id", as_index=False)["ts"].min().rename(columns={"ts": "track_start"})


def main() -> int:
    print("=" * 78)
    print("A3-UNBLOCK — strict UTC registry as-of boundary check")
    print("=" * 78)
    print(f"repo root: {REPO}")
    print("pandas expression under test:")
    print("    pd.to_datetime(ts, unit='s', utc=True).dt.normalize()\n")

    reg = pd.read_csv(REPO / "registry_history.csv", usecols=["ship_id", "date"])
    reg["date_day"] = pd.to_datetime(reg["date"], utc=True).dt.normalize()

    ok = True
    print(f"{'split':11s} {'joined':>8s} {'strict':>7s} {'sameday':>8s} "
          f"{'later':>6s} {'loose':>6s}   result")
    for name, path in SPLITS:
        ts = track_starts(path)

        # THE documented Series-safe expression: utc=True then .dt.normalize()
        ts["track_day_utc"] = pd.to_datetime(ts["track_start"], unit="s", utc=True).dt.normalize()
        # loose comparison needs the raw timestamp in UTC
        ts["track_ts_utc"] = pd.to_datetime(ts["track_start"], unit="s", utc=True)

        j = reg.merge(ts[["ship_id", "track_day_utc", "track_ts_utc"]], on="ship_id", how="inner")

        strict_excl = int((j["date_day"] >= j["track_day_utc"]).sum())
        same_day = int((j["date_day"] == j["track_day_utc"]).sum())
        later = int((j["date_day"] > j["track_day_utc"]).sum())
        loose_excl = int((j["date_day"] >= j["track_ts_utc"]).sum())

        good = (
            strict_excl == EXPECTED_STRICT[name]
            and same_day == EXPECTED_SAMEDAY[name]
            and later == EXPECTED_LATER[name]
            and loose_excl == EXPECTED_LOOSE[name]
        )
        ok = ok and good
        print(f"{name:11s} {len(j):>8,} {strict_excl:>7,} {same_day:>8,} "
              f"{later:>6,} {loose_excl:>6,}   {'OK' if good else 'MISMATCH'}")

    print()
    assert ok, "boundary counts did not match the enforced 84/21/24 (2/0/0, 82/21/24) rule"
    print("PASS: strict rule excludes 84 / 21 / 24 (same-day 2 / 0 / 0; later-day 82 / 21 / 24);")
    print("      loose rule excludes 82 / 21 / 24.")
    print("      The documented pandas Series expression runs without error and matches SQL.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
