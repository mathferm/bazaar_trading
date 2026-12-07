"""Units really traded in each 5-minute step, recovered from the MovingWeek columns.

    python3 data/compute_demand.py                           # all items
    python3 data/compute_demand.py RECOMBOBULATOR_3000       # one item
    python3 data/compute_demand.py --causal                  # estimates use the past only

Writes data/demand/{ITEM}_demand.csv:
    demand            units instant-bought during the step  (from buyMovingWeek)
    supply            units instant-sold during the step    (from sellMovingWeek)
    *_observed        True = read directly in the data, False = estimated or missing
    *_weekly_avg      MovingWeek / 2016, what bazaar_rl/data.py uses today

How MovingWeek behaves in these files (see the checks printed by the script):
it grows with every trade, and from time to time the oldest block, traded 7 days
earlier, is removed all at once (every 30 minutes since July 2024, less regularly
before). So between two removals the increase over 5 minutes IS the volume of
those 5 minutes. On a removal step the increase is mixed with the removed block,
so that step is estimated from its neighbours.
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
CSV = HERE / "csv"
OUT = HERE / "demand"
WEEK = 2016             # 5-min steps in 7 days
CYCLE = 6               # steps between two removals (30 min), since July 2024
REGULAR_SINCE = "2024-07-10"
MAX_GAP = 3             # longest run of unknown steps that gets estimated
SIDES = {"demand": "buyMovingWeek", "supply": "sellMovingWeek"}


def reconstruct(moving_week, causal=False):
    """moving_week: raw MovingWeek on a regular 5-min index, NaN where the data is missing.

    Returns (volume per step, boolean "directly observed")."""
    d = moving_week.diff()                          # NaN if this reading or the previous one is missing
    removal = d < 0
    # a step on the 30-min schedule is a removal step even if its increase stays positive
    other = removal.shift(2 * CYCLE if causal else -CYCLE, fill_value=False)
    removal = removal | (removal.shift(CYCLE, fill_value=False) & other)
    observed = d.notna() & ~removal
    volume = d.where(observed)
    if causal:                                      # mean of the observed steps of the last hour
        estimate = volume.rolling(12, min_periods=12 - MAX_GAP).mean()
    else:                                           # straight line between the neighbours, short holes only
        unknown = volume.isna()
        run = unknown.groupby((~unknown).cumsum()).transform("sum")
        estimate = volume.interpolate(limit_area="inside").where(run <= MAX_GAP)
    return volume.fillna(estimate), observed


def check(moving_week, volume, observed):
    """Numbers that tell whether the reconstruction can be trusted."""
    d = moving_week.diff()
    # 1. adding up 7 days of reconstructed volume must give MovingWeek back
    total = volume.rolling(WEEK, min_periods=int(0.95 * WEEK)).mean() * WEEK
    ratio = (total / moving_week).median()
    # 2. what a removal takes away must match what was traded in that half hour one week before
    block = volume.rolling(CYCLE).sum().shift(WEEK)
    removed = (volume - d).where(d < 0)
    pair = pd.concat([removed, block], axis=1).loc[REGULAR_SINCE:].dropna()
    corr = pair.rank().corr().iloc[0, 1]
    # 3. how wrong the weekly average is, step by step
    rel = (volume / (moving_week / WEEK)).dropna()
    return {"observed": f"{observed.mean():.0%}", "estimated": f"{(volume.notna() & ~observed).mean():.0%}",
            "unknown": f"{volume.isna().mean():.1%}", "7-day sum / MovingWeek": round(float(ratio), 3),
            "removed vs week before (rank corr)": round(float(corr), 2),
            "steps below half the average": f"{(rel < 0.5).mean():.0%}",
            "steps above twice the average": f"{(rel > 2).mean():.0%}"}


def run(item, causal):
    df = pd.read_csv(CSV / f"{item}_5min.csv", usecols=["timestamp", *SIDES.values()])
    df.index = pd.to_datetime(df.pop("timestamp"), utc=True)
    df = df.asfreq("5min")                          # raw values: holes must stay holes, never forward-filled
    out, report = pd.DataFrame(index=df.index), {}
    for side, column in SIDES.items():
        volume, observed = reconstruct(df[column], causal)
        out[side] = volume.round(1)
        out[f"{side}_observed"] = observed
        out[f"{side}_weekly_avg"] = (df[column] / WEEK).round(1)
        report[side] = check(df[column], volume, observed)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"{item}_demand{'_causal' if causal else ''}.csv"
    out.rename_axis("timestamp").to_csv(path)
    print(f"\n=== {item}  ->  {path.name}")
    print(pd.DataFrame(report).to_string())


if __name__ == "__main__":
    available = sorted(p.name.removesuffix("_5min.csv") for p in CSV.glob("*_5min.csv"))
    ap = argparse.ArgumentParser()
    ap.add_argument("items", nargs="*", help="default: every csv in data/csv")
    ap.add_argument("--causal", action="store_true", help="estimate missing steps from the past only")
    a = ap.parse_args()
    for item in a.items or available:
        if item not in available:
            raise SystemExit(f"unknown item {item}; available: {', '.join(available)}")
        run(item, a.causal)
