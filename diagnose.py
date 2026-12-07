"""Why does PPO differ from the margin flipper? P&L decomposition, behaviour, and a 'stale order' counterfactual,
on the same test episodes as train.py. Analysis only: the baselines used by train.py are not modified.

    python3 diagnose.py                          # all items (a few minutes)
    python3 diagnose.py --items FINE_JADE_GEM
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bazaar_rl.baselines import Flipper
from bazaar_rl.data import ITEMS, TAX, load_all
from bazaar_rl.env import BazaarEnv
from bazaar_rl.evaluate import make_episodes

ROOT = Path(__file__).parent
ORDER = ["flipper", "flipper+reprice", "PPO", "PPO+reprice"]


def reprice(env):
    """Counterfactual: never leave a bid above the current top bid price, nor an ask below the current top ask price."""
    btop, stop = env.top_prices()
    if env.buy_rem > 0 and env.buy_px > btop + 1e-6:
        env._cancel_buy(); env._place_buy(btop, True)
    if env.sell_rem > 0 and env.sell_px < stop - 1e-6:
        env._cancel_sell(); env._place_sell(stop, True)


class Tracker:
    """Follows one episode and splits its P&L: total = edge - tax + price moves on stock - final stock haircut."""

    def __init__(self):
        self.edge = self.tax = self.hold = 0.0
        self.buy_val = self.buy_stale = self.sell_val = self.sell_stale = 0.0
        self.inv_frac = 0.0
        self.steps = 0
        self.actions = np.zeros(9)

    def step(self, env, a):
        t, n0 = env.t, len(env.fill_log)
        btop, stop = env.top_prices()
        d = env.data
        mid0, mid1 = (d.ask[t] + d.bid[t]) / 2, (d.ask[t + 1] + d.bid[t + 1]) / 2
        obs, _, _, done, info = env.step(a)
        bought = sold = 0.0
        for _, side, q, px in env.fill_log[n0:]:
            m = mid0 if side.startswith("insta") else mid1
            sign = 1 if side.endswith("buy") else -1
            self.edge += sign * q * (m - px)                    # gain against the mid price
            self.tax += q * px * TAX
            if side == "buy":
                bought += q; self.buy_val += q * px; self.buy_stale += q * px * (px > btop + 1e-6)
            if side == "sell":
                sold += q; self.sell_val += q * px; self.sell_stale += q * px * (px < stop - 1e-6)
        held = env.inv_total - bought + sold                    # units held while the mid moved from t to t+1
        self.hold += held * (mid1 - mid0)
        self.inv_frac += env.inv_total * mid1 / max(env.eq, 1.0)
        self.steps += 1
        self.actions[a] += 1
        return obs, done, info

    def row(self, env, info):
        c, d, t = env.capital, env.data, env.t
        haircut = env.inv_total * ((d.ask[t] + d.bid[t]) / 2 - d.bid[t] * (1 - TAX))
        total = self.edge - self.tax + self.hold - haircut
        assert abs(total / c * 100 - info["final_return_pct"]) < 0.1, "P&L decomposition does not add up"
        return {"return": info["final_return_pct"], "edge": self.edge / c * 100, "tax": -self.tax / c * 100,
                "price_moves": self.hold / c * 100, "end_stock": -haircut / c * 100,
                "turnover": (self.buy_val + self.sell_val) / c,
                "stale_buy_pct": 100 * self.buy_stale / max(self.buy_val, 1),
                "stale_sell_pct": 100 * self.sell_stale / max(self.sell_val, 1),
                "capital_in_stock_pct": 100 * self.inv_frac / self.steps,
                **{f"a{i}": 100 * v / self.steps for i, v in enumerate(self.actions)}}


def run_item(item):
    torch.set_num_threads(1)
    items = load_all([item])
    eps = make_episodes(items, "test", 20, seed=2026)
    mdir = ROOT / "models" / item
    venv = VecNormalize.load(mdir / "best_vecnorm.pkl", DummyVecEnv([lambda: BazaarEnv(items, "test")]))
    venv.training = False
    model = PPO.load(mdir / "best_model")
    rows = []
    for name, policy, fix in (("flipper", Flipper(min_margin=0.02), False),
                              ("flipper+reprice", Flipper(min_margin=0.02), True),
                              ("PPO", None, False), ("PPO+reprice", None, True)):
        envs = [BazaarEnv(items, "test") for _ in eps]
        obs = np.stack([e.reset(options=ep)[0] for e, ep in zip(envs, eps)])
        trackers = [Tracker() for _ in eps]
        active = list(range(len(eps)))
        while active:
            if fix:
                for k in active:
                    reprice(envs[k]); obs[k] = envs[k]._obs()
            if policy is None:
                acts = model.predict(venv.normalize_obs(obs[active]), deterministic=True)[0]
            else:
                acts = [policy(envs[k]) for k in active]
            nxt = []
            for k, a in zip(active, acts):
                obs[k], done, info = trackers[k].step(envs[k], int(a))
                if done:
                    rows.append({"item": item, "strategy": name, **trackers[k].row(envs[k], info)})
                else:
                    nxt.append(k)
            active = nxt
    d = items[item]
    lo, hi = d.split_range("test")
    bid_top = np.minimum(d.bid + 0.1, d.ask - 0.1)
    ask_top = np.maximum(d.ask - 0.1, d.bid + 0.1)
    margin = (ask_top * (1 - TAX) / (bid_top * (1 + TAX)) - 1)[lo:hi]
    print(item, "done", flush=True)
    out = pd.DataFrame(rows)
    out["opportunity_pct"] = 100 * np.mean(margin > 0.02)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--items", nargs="+", default=ITEMS, choices=ITEMS, metavar="ITEM")
    ap.add_argument("--jobs", type=int, default=6, help="number of items analysed in parallel")
    args = ap.parse_args()

    with ProcessPoolExecutor(min(args.jobs, len(args.items))) as pool:
        df = pd.concat(pool.map(run_item, args.items))
    (ROOT / "results").mkdir(exist_ok=True)
    df.to_csv(ROOT / "results" / "diagnose.csv", index=False)

    pd.set_option("display.width", 250)
    g = df.groupby(["item", "strategy"]).mean()
    print("\nReturn %/month\n", g["return"].unstack()[ORDER].round(1).to_string())
    m = g.groupby("strategy").mean().loc[ORDER]
    print("\nAverage over items (P&L in % of starting capital per month; turnover in multiples of capital)\n",
          m[["return", "edge", "tax", "price_moves", "end_stock", "turnover",
             "stale_buy_pct", "stale_sell_pct", "capital_in_stock_pct"]].round(1).T.to_string())
    print("\nActions (% of steps): 0 wait, 1 buy top, 2 buy passive, 3 cancel buy, 4 sell top, "
          "5 sell passive, 6 cancel sell, 7 insta sell, 8 insta buy")
    print(m[[f"a{i}" for i in range(9)]].round(1).T.to_string())
    print("\nShare of test time with top-of-book net margin > 2%\n",
          g["opportunity_pct"].unstack()["PPO"].round(1).to_string())
    for col in ["edge", "price_moves", "stale_buy_pct", "stale_sell_pct", "turnover", "capital_in_stock_pct"]:
        print(f"\n{col}\n", g[col].unstack()[ORDER].round(1).to_string())
