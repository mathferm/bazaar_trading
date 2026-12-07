"""One agent for all items: ten order books, one shared pile of cash, ONE action per 5-minute step.

Observation: the same 20 inputs for each item (200 in total), in the order of ITEMS
    9 market and time inputs, 8 about the agent's own orders on this item, the time before the next
    election, the volume bought over the last 30 min and the last 24 h.
    (the cash and the election timer are the same for every item, they are repeated)
Action: MultiDiscrete([1 + 4 * n_items, len(QUANTITIES)])
    first number : 0 = wait, then for each item: buy at top, sell at top, cancel buy, cancel sell
    second number: share of the cash spent when the action is "buy at top" (ignored otherwise)
    "sell at top" always sells everything the agent holds of this item.
With per_item=True the agent decides on EVERY item at every step instead:
    MultiDiscrete([5] * n_items + [5] * n_items): for each item  0 = wait, 1 = buy at top, 2 = sell at top,
    3 = cancel buy, 4 = cancel sell, then for each item the share of the cash used if it buys.
    Cancels and sells are done first (they free cash), then the buys in a random order (no item is favoured).
The simulation of the orders is the one of bazaar_rl/env.py (same fill rule, same tax).
"""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .data import FEATURE_NAMES, TAX, VOLUME_NAMES
from .election import PERIOD_MIN, minutes_to_election

TICK = 0.1
MARKET_INPUTS = ("log_spread", "spread_vs_week", "dev_288", "dev_2016", "ask_depth_weeks", "buy_orders_rel",
                 "sell_orders_rel", "hour_sin", "hour_cos")
VOLUME_INPUTS = ("buy_30m", "buy_24h")
INPUTS_PER_ITEM = len(MARKET_INPUTS) + 8 + 1 + len(VOLUME_INPUTS)           # 20
# columns of one item's 20 inputs that are the same for every item: hour (sin, cos), cash left, election timer
SHARED_COLUMNS = [MARKET_INPUTS.index("hour_sin"), MARKET_INPUTS.index("hour_cos"), len(MARKET_INPUTS),
                  len(MARKET_INPUTS) + 8]
QUANTITIES = (0.1, 0.25, 0.5, 0.75, 1.0)                                    # share of the cash for a buy
ORDERS = ("buy at top", "sell at top", "cancel buy", "cancel sell")
BUY_TOP, SELL_TOP, CANCEL_BUY, CANCEL_SELL = range(4)


def decisions(action, n_items, per_item):
    """The orders contained in one action: list of (item, order, quantity index), order -1 = wait."""
    action = np.asarray(action).astype(int)
    if per_item:
        return [(i, int(action[i]) - 1, int(action[n_items + i])) for i in range(n_items)]
    a = int(action[0])
    if a == 0:
        return [(-1, -1, 0)]
    i, order = divmod(a - 1, len(ORDERS))
    return [(i, order, int(action[1]))]


def action_name(a, names):
    """Readable name of the first number of an action."""
    if a == 0:
        return "wait"
    item, order = divmod(a - 1, len(ORDERS))
    return f"{ORDERS[order]} {names[item]}"


class PortfolioData:
    """Everything the environment reads, stacked once so that many environments can share it."""

    def __init__(self, items):
        self.names = list(items)
        first = next(iter(items.values()))
        assert all(np.array_equal(d.ts, first.ts) for d in items.values()), "items must share the same time grid"
        assert all(d.real_sell is not None and d.volume_feats is not None for d in items.values()), \
            "load the items with real_flow=True"
        self.ts = first.ts
        market = [FEATURE_NAMES.index(n) for n in MARKET_INPUTS]
        volume = [VOLUME_NAMES.index(n) for n in VOLUME_INPUTS]
        stack = lambda f, dtype=np.float64: np.stack([f(d) for d in items.values()], axis=1).astype(dtype)  # (T, items)
        self.market = np.stack([d.feats[:, market] for d in items.values()], axis=1).astype(np.float32)
        self.volume = np.stack([d.volume_feats[:, volume] for d in items.values()], axis=1).astype(np.float32)
        self.bid, self.ask = stack(lambda d: d.bid), stack(lambda d: d.ask)
        self.real_sell, self.real_buy = stack(lambda d: d.real_sell), stack(lambda d: d.real_buy)   # row t+1 = step t -> t+1
        self.valid = stack(lambda d: d.valid, bool)
        self.countdown = (minutes_to_election(self.ts) / PERIOD_MIN).astype(np.float32)
        self.split_range = first.split_range


def make_episodes(data, split, n, horizon=30 * 288, seed=123):
    """n random months of the split, the same for every strategy."""
    rng = np.random.default_rng(seed)
    lo, hi = data.split_range(split)
    return [{"start": int(s), "seed": int(rng.integers(1 << 30))} for s in rng.integers(lo + 2016, hi - horizon - 1, n)]


class PortfolioEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, data, split="train", capital=100e6, horizon=30 * 288, fill_share=0.5, seed=None,
                 merge_sell=True, per_item=False,
                 shared_inputs=False, quantities=QUANTITIES):
        self.data, self.split, self.capital, self.horizon = data, split, float(capital), horizon
        self.fill_share = fill_share
        self.per_item = per_item
        self.quantities = tuple(quantities)         # shares of the cash a buy can use
        self.shared_inputs = shared_inputs          # write the inputs common to all items once: 16 x n + 4
        self.merge_sell = merge_sell        # "sell at top" also puts the units bought since into the resting order
        self.n = len(data.names)
        self.rng = np.random.default_rng(seed)
        self.lo, self.hi = data.split_range(split)
        size = self.n * (INPUTS_PER_ITEM - len(SHARED_COLUMNS)) + len(SHARED_COLUMNS) if shared_inputs             else self.n * INPUTS_PER_ITEM
        self.observation_space = spaces.Box(-np.inf, np.inf, (size,), np.float32)
        if per_item:
            self.action_space = spaces.MultiDiscrete([1 + len(ORDERS)] * self.n + [len(self.quantities)] * self.n)
        else:
            self.action_space = spaces.MultiDiscrete([1 + len(ORDERS) * self.n, len(self.quantities)])

    # ------------------------------------------------------------------ state
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "seed" in options or seed is not None:
            self.rng = np.random.default_rng(options.get("seed", seed))
        start = options.get("start")
        self.t0 = int(start) if start is not None else int(self.rng.integers(self.lo + 2016, self.hi - self.horizon - 1))
        self.t = self.t0
        self.cash = self.capital
        n = self.n
        self.inv, self.avg_cost = np.zeros(n), np.zeros(n)               # free units, average cost per unit
        self.buy_rem, self.buy_px, self.buy_top = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        self.sell_rem, self.sell_px, self.sell_top = np.zeros(n), np.zeros(n), np.zeros(n, bool)
        self.eq = self.capital
        self.n_trades = 0
        return self._obs(), {"start": self.t0}

    def _equity(self):
        bid = self.data.bid[self.t]
        return (self.cash + (self.buy_rem * self.buy_px * (1 + TAX)).sum()
                + ((self.inv + self.sell_rem) * bid * (1 - TAX)).sum())

    def _obs(self):
        d, t, cap = self.data, self.t, self.capital
        bid, ask = d.bid[t], d.ask[t]
        total = self.inv + self.sell_rem
        basis = np.where(total > 0, np.clip(bid * (1 - TAX) / np.maximum(self.avg_cost, 1e-9) - 1, -1, 1) * 10, 0.0)
        own = np.stack([
            np.full(self.n, self.cash / cap),                                              # cash left
            self.inv * bid / cap,                                                          # stock held
            self.sell_rem * bid / cap,                                                     # stock in the sell order
            np.where(self.buy_rem > 0, np.clip(self.buy_px / bid - 1, -1, 1) * 10, 0.0),   # buy order distance to best
            np.where(self.sell_rem > 0, np.clip(self.sell_px / ask - 1, -1, 1) * 10, 0.0),
            (self.buy_rem > 0) & self.buy_top & (self.buy_px >= bid),                      # buy order is first
            (self.sell_rem > 0) & self.sell_top & (self.sell_px <= ask),
            basis,                                                                         # profit if sold now
        ], axis=1)
        obs = np.concatenate([d.market[t], own, np.full((self.n, 1), d.countdown[t]), d.volume[t]], axis=1)
        if self.shared_inputs:
            keep = [c for c in range(INPUTS_PER_ITEM) if c not in SHARED_COLUMNS]
            return np.concatenate([obs[:, keep].ravel(), obs[0, SHARED_COLUMNS]]).astype(np.float32)
        return obs.astype(np.float32).ravel()

    # ------------------------------------------------------------------ orders
    def _top_prices(self, i):
        bid, ask = self.data.bid[self.t, i], self.data.ask[self.t, i]
        return round(min(bid + TICK, ask - TICK), 1), round(max(ask - TICK, bid + TICK), 1)

    def _cancel_buy(self, i):
        self.cash += self.buy_rem[i] * self.buy_px[i] * (1 + TAX)
        self.buy_rem[i] = 0.0

    def _cancel_sell(self, i):
        self.inv[i] += self.sell_rem[i]
        self.sell_rem[i] = 0.0

    def _buy_top(self, i, share):
        px, _ = self._top_prices(i)
        if self.buy_rem[i] > 0:
            if abs(self.buy_px[i] - px) < 1e-9 or (self.buy_top[i] and self.buy_px[i] >= self.data.bid[self.t, i]):
                return                                  # already at the top: keep the place in the queue
            self._cancel_buy(i)
        q = np.floor(self.cash * share / (px * (1 + TAX)))
        if q >= 1:
            self.cash -= q * px * (1 + TAX)
            self.buy_rem[i], self.buy_px[i], self.buy_top[i] = q, px, True

    def _sell_top(self, i):
        _, px = self._top_prices(i)
        if self.sell_rem[i] > 0:
            if abs(self.sell_px[i] - px) < 1e-9 or (self.sell_top[i] and self.sell_px[i] <= self.data.ask[self.t, i]):
                if self.merge_sell:
                    self.sell_rem[i] += self.inv[i]
                    self.inv[i] = 0.0
                return
            self._cancel_sell(i)
        if self.inv[i] >= 1:
            self.sell_rem[i], self.sell_px[i], self.sell_top[i] = self.inv[i], px, True
            self.inv[i] = 0.0

    def _do(self, i, order, q):
        if order == BUY_TOP:
            self._buy_top(i, self.quantities[q])
        elif order == SELL_TOP:
            self._sell_top(i)
        elif order == CANCEL_BUY:
            self._cancel_buy(i)
        elif order == CANCEL_SELL:
            self._cancel_sell(i)

    def _act(self, action):
        todo = [d for d in decisions(action, self.n, self.per_item) if d[1] >= 0]
        todo.sort(key=lambda d: d[1] == BUY_TOP)                 # sells and cancels first: they free cash
        first_buy = next((k for k, d in enumerate(todo) if d[1] == BUY_TOP), len(todo))
        buys = todo[first_buy:]
        if len(buys) > 1:
            buys = [buys[k] for k in self.rng.permutation(len(buys))]
        for i, order, q in todo[:first_buy] + buys:
            self._do(i, order, q)

    def _fills(self, n):
        """Units really traded between t and t+1 (n), a random share of them reaches our orders."""
        d, t, rng = self.data, self.t, self.rng
        for i in range(self.n):
            if not d.valid[n, i]:
                continue
            if self.buy_rem[i] > 0 and min(d.bid[t, i], d.bid[n, i]) <= self.buy_px[i]:
                share = np.clip(rng.normal(self.fill_share, 0.15), 0.0, 1.0)
                f = min(self.buy_rem[i], float(rng.poisson(d.real_sell[n, i] * share)))
                if f > 0:
                    cost = self.buy_px[i] * (1 + TAX)
                    total = self.inv[i] + self.sell_rem[i]
                    self.avg_cost[i] = (self.avg_cost[i] * total + f * cost) / (total + f)
                    self.buy_rem[i] -= f
                    self.inv[i] += f
                    self.n_trades += 1
            if self.sell_rem[i] > 0 and max(d.ask[t, i], d.ask[n, i]) >= self.sell_px[i]:
                share = np.clip(rng.normal(self.fill_share, 0.15), 0.0, 1.0)
                f = min(self.sell_rem[i], float(rng.poisson(d.real_buy[n, i] * share)))
                if f > 0:
                    self.sell_rem[i] -= f
                    self.cash += f * self.sell_px[i] * (1 - TAX)
                    self.n_trades += 1

    # ------------------------------------------------------------------ step
    def step(self, action):
        self._act(action)
        n = self.t + 1
        self._fills(n)
        self.t = n
        eq = self._equity()
        reward = (eq - self.eq) / self.capital * 100.0                 # percent of the starting capital
        self.eq = eq
        done = self.t - self.t0 >= self.horizon
        info = {}
        if done:
            info = {"final_return_pct": (eq / self.capital - 1) * 100, "n_trades": self.n_trades, "start": self.t0}
        return self._obs(), reward, False, done, info
