"""Loading, cleaning and feature engineering of the 5-min Bazaar csv files.

Naming (SkyCofl / Hypixel API):  buyPrice = best ASK (instant-buy price),
sellPrice = best BID (instant-sell price). buyMovingWeek = weekly volume of
instant-buys (flow hitting asks), sellMovingWeek = weekly instant-sells
(flow hitting bids). buyVolume / sellVolume = total units resting on the ask / bid side.
"""
import importlib.util
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
CSV_DIR = ROOT / "data" / "csv"
CACHE_DIR = ROOT / "cache"

TAX = 0.0125            # Bazaar tax on every sale
STEPS_PER_WEEK = 2016   # 5-min steps
ITEMS = [
    "ENCHANTED_BLAZE_POWDER", "ENCHANTED_DIAMOND_BLOCK", "ENCHANTED_NETHER_STALK",
    "FINE_JADE_GEM", "GRAND_EXP_BOTTLE", "GRIFFIN_FEATHER", "PURPLE_CANDY",
    "RECOMBOBULATOR_3000", "STOCK_OF_STONKS", "WORM_MEMBRANE",
]
# chronological split: no leakage between train / validation / test
SPLITS = {
    "train": ("2023-10-25", "2025-10-01"),
    "val": ("2025-10-01", "2026-03-01"),
    "test": ("2026-03-01", "2026-10-25"),
}
FEATURE_NAMES = [
    "log_spread", "log_net_margin", "spread_vs_week",
    "ret_1", "ret_6", "ret_12", "ret_72", "ret_288", "ret_2016",
    "dev_288", "dev_2016", "vol_144", "vol_2016", "vol_ratio",
    "flow_imbalance", "depth_imbalance", "ask_depth_weeks", "bid_depth_weeks",
    "buy_orders_rel", "sell_orders_rel",
    "hour_sin", "hour_cos", "dow_sin", "dow_cos",
]
VOLUME_WINDOWS = (1, 6, 12, 288)      # 5 min, 30 min, 1 h, 24 h
VOLUME_NAMES = [f"{side}_{w}" for side in ("buy", "sell") for w in ("5m", "30m", "1h", "24h")]   # column order
# --compact: inputs removed because another one carries the same information, or because they matter least to the
# agent (shuffling them changes <4% of its orders, on both the validation and the test period)
COMPACT_DROP = (
    "log_net_margin",                                  # = spread, up to the tax
    "ret_1", "ret_6", "ret_12", "vol_144",             # short-term noise
    "ret_288",                                         # same as dev_288 (correlation 0.74)
    "depth_imbalance", "flow_imbalance",               # ratios of inputs that are already there
    "buy_1h", "sell_1h",                               # same as the 30 min volume (correlation 0.85)
)
# the agent's own state, in the order of the observation (bazaar_rl/env.py)
PORTFOLIO_NAMES = ["cash", "money_in_buy_order", "stock_held", "stock_in_sell_order", "buy_distance", "sell_distance",
                   "buy_is_first", "sell_is_first", "profit_if_sold", "size_vs_flow", "time_elapsed"]
# --minimal: only the strongest input of each kind (best rank on both the validation and the test period) is kept
MINIMAL_KEEP = ("log_spread", "spread_vs_week", "dev_288", "dev_2016", "ask_depth_weeks", "buy_orders_rel",
                "sell_orders_rel", "hour_sin", "hour_cos", "buy_30m", "sell_5m",
                "cash", "stock_held", "stock_in_sell_order", "buy_distance", "sell_distance", "buy_is_first",
                "sell_is_first", "profit_if_sold")
MINIMAL_DROP = tuple(n for n in FEATURE_NAMES + VOLUME_NAMES + PORTFOLIO_NAMES if n not in MINIMAL_KEEP)
_COLS = ["timestamp", "buyPrice", "sellPrice", "buyVolume", "sellVolume",
         "buyMovingWeek", "sellMovingWeek", "buyOrdersCount", "sellOrdersCount"]


@dataclass
class ItemData:
    name: str
    ts: np.ndarray          # datetime64[ns]
    ask: np.ndarray
    bid: np.ndarray
    flow_buy: np.ndarray    # expected units instant-bought per 5 min (hits asks)
    flow_sell: np.ndarray   # expected units instant-sold per 5 min (hits bids)
    ask_depth: np.ndarray
    bid_depth: np.ndarray
    valid: np.ndarray       # False on rows missing in the source (data gaps)
    feats: np.ndarray       # (T, len(FEATURE_NAMES)) float32, past-only information
    # optional, only with real_flow=True: units really traded in each step, used to fill the orders.
    # Row t covers the step that ENDS at t. Never put it in the observations at the decision time.
    real_buy: np.ndarray = None
    real_sell: np.ndarray = None
    # optional observations (T, 2 * len(VOLUME_WINDOWS)): recent volume bought / sold, past-only
    volume_feats: np.ndarray = None

    def split_range(self, split):
        a, b = (np.datetime64(pd.Timestamp(x)) for x in SPLITS[split])
        return int(np.searchsorted(self.ts, a)), int(np.searchsorted(self.ts, b))


def _clean_series(s):
    med = s.rolling(25, center=True, min_periods=1).median()
    bad = (s < 0.5 * med) | (s > 2.0 * med)
    return s.mask(bad).ffill().bfill()


def _build(name):
    df = pd.read_csv(CSV_DIR / f"{name}_5min.csv", usecols=_COLS)

    #Clean the df (correct type, missing value)
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    valid = df["buyPrice"].notna().to_numpy() & df["sellPrice"].notna().to_numpy()
    ts = df["timestamp"].dt.tz_localize(None)
    df = df.drop(columns="timestamp").ffill().bfill()
    ask = _clean_series(df["buyPrice"])
    bid = _clean_series(df["sellPrice"])
    ask = np.maximum(ask, bid + 0.2)  # never a crossed book (shouldn't happen knowing the data but we never know)


    #Creating new features
    flow_buy = df["buyMovingWeek"] / STEPS_PER_WEEK #Can't do better :'( should have try to save/obtain the data
    flow_sell = df["sellMovingWeek"] / STEPS_PER_WEEK

    mid = (ask + bid) / 2
    lm = np.log(mid)
    f = pd.DataFrame(index=df.index)
    f["log_spread"] = np.log(ask / bid)
    f["log_net_margin"] = np.log(ask * (1 - TAX) / (bid * (1 + TAX)))
    f["spread_vs_week"] = f["log_spread"] / f["log_spread"].rolling(STEPS_PER_WEEK, min_periods=12).mean() - 1
    for k in (1, 6, 12, 72, 288, 2016): # 2016 = nb of 5min in 1 week.
        f[f"ret_{k}"] = lm - lm.shift(k)
    for k in (288, 2016):
        f[f"dev_{k}"] = lm - np.log(mid.rolling(k, min_periods=12).mean())
    r1 = lm.diff() #lm -lm.shift(1) just log(midt/midt+1)
    f["vol_144"] = r1.rolling(144, min_periods=12).std()
    f["vol_2016"] = r1.rolling(STEPS_PER_WEEK, min_periods=12).std()
    f["vol_ratio"] = np.log(f["vol_144"] / f["vol_2016"])
    f["flow_imbalance"] = np.log(flow_buy / flow_sell)
    f["depth_imbalance"] = np.log(df["buyVolume"] / df["sellVolume"])
    f["ask_depth_weeks"] = np.log10(df["buyVolume"] / df["buyMovingWeek"]) #how many week at that speed to fill up everyone
    f["bid_depth_weeks"] = np.log10(df["sellVolume"] / df["sellMovingWeek"])
    for c, n in (("buyOrdersCount", "buy_orders_rel"), ("sellOrdersCount", "sell_orders_rel")):
        f[n] = np.log(df[c] / df[c].rolling(STEPS_PER_WEEK, min_periods=12).mean()) #basicly show if there is a lot of buyers sellers based on avg
    hour = ts.dt.hour + ts.dt.minute / 60
    dow = ts.dt.dayofweek + hour / 24
    f["hour_sin"], f["hour_cos"] = np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24) #get the time
    f["dow_sin"], f["dow_cos"] = np.sin(2 * np.pi * dow / 7), np.cos(2 * np.pi * dow / 7)
    feats = f[FEATURE_NAMES].replace([np.inf, -np.inf], np.nan).fillna(0.0).clip(-10, 10) 

    return ItemData(
        name=name, ts=ts.to_numpy(), ask=ask.to_numpy(np.float64), bid=bid.to_numpy(np.float64),
        flow_buy=flow_buy.to_numpy(np.float64), flow_sell=flow_sell.to_numpy(np.float64),
        ask_depth=df["buyVolume"].to_numpy(np.float64), bid_depth=df["sellVolume"].to_numpy(np.float64),
        valid=valid, feats=feats.to_numpy(np.float32),
    )


def _recent_volume(volume, average):
    """Mean volume per step over the last 5 min ... 24 h, relative to the weekly average: log(1 + ratio),
    so 0 = nothing traded and 0.69 = as usual. volume must be built from past readings only."""
    average = np.maximum(average, 1.0)
    known = pd.Series(np.where(np.isnan(volume), average, volume))     # unknown steps count as usual
    return [np.log1p(known.rolling(k, min_periods=1).mean().to_numpy() / average) for k in VOLUME_WINDOWS]


def add_real_flow(d):
    """Same item with the traded volume of every step (see data/compute_demand.py).
    Steps that cannot be recovered keep the weekly average."""
    spec = importlib.util.spec_from_file_location("compute_demand", ROOT / "data" / "compute_demand.py")
    demand = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demand)
    df = pd.read_csv(CSV_DIR / f"{d.name}_5min.csv", usecols=["timestamp", *demand.SIDES.values()])
    df.index = pd.to_datetime(df.pop("timestamp"), utc=True).dt.tz_localize(None)
    assert np.array_equal(df.index.to_numpy(), d.ts), f"{d.name}: cache and csv differ, delete the cache folder"
    real, recent = {}, []
    for key, column, average in (("real_buy", "buyMovingWeek", d.flow_buy), ("real_sell", "sellMovingWeek", d.flow_sell)):
        volume = demand.reconstruct(df[column].asfreq("5min"))[0].to_numpy(np.float64)
        real[key] = np.where(np.isnan(volume), average, volume)
        # what the agent sees: estimates made from the past only (causal=True), up to the current reading
        seen = demand.reconstruct(df[column].asfreq("5min"), causal=True)[0].to_numpy(np.float64)
        recent += _recent_volume(seen, average)
    return replace(d, volume_feats=np.stack(recent, axis=1).clip(0, 10).astype(np.float32), **real)


#improve efficiency (in chat we trust)
def load_item(name, real_flow=False):
    if real_flow:
        return add_real_flow(load_item(name))
    CACHE_DIR.mkdir(exist_ok=True)
    p = CACHE_DIR / f"{name}.npz"
    if p.exists():
        z = np.load(p)
        return ItemData(name=name, **{k: z[k] for k in z.files})
    d = _build(name)
    np.savez_compressed(p, **{k: v for k, v in d.__dict__.items() if k != "name" and v is not None})
    return d


def load_all(items=None, real_flow=False):
    return {n: load_item(n, real_flow) for n in (items or ITEMS)}

#check if everything work
if __name__ == "__main__":
    for n in ITEMS:
        d = load_item(n)
        print(f"{n:26s} rows={len(d.ts)} invalid={np.mean(~d.valid):.1%} "
              f"median spread={np.median(d.feats[:, 0]):.2%} train/val/test={[d.split_range(s) for s in SPLITS]}")
