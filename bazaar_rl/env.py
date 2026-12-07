import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .data import FEATURE_NAMES, PORTFOLIO_NAMES, TAX, VOLUME_NAMES
from .election import PERIOD_MIN, minutes_to_election, minutes_to_spooky

TICK = 0.1
A_WAIT, A_BUY_TOP, A_BUY_PASSIVE, A_CANCEL_BUY, A_SELL_TOP, A_SELL_PASSIVE, A_CANCEL_SELL, A_INSTA_SELL, A_INSTA_BUY = range(9)
N_ACTIONS = 9
N_PORTFOLIO = 11


class BazaarEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, items, split="train", capital=100e6, horizon=30 * 288, passive_offset=0.01,fill_share=0.5, seed=None, election=False, spooky=False,
                 volume_inputs=False, drop=()):
        self.items, self.names = items, list(items)
        self.split, self.capital, self.horizon = split, float(capital), horizon
        self.passive = passive_offset
        self.fill_share = fill_share
        self.rng = np.random.default_rng(seed)
        unknown = set(drop) - set(FEATURE_NAMES) - set(VOLUME_NAMES) - set(PORTFOLIO_NAMES)
        assert not unknown, f"unknown inputs to drop: {unknown}"
        self.keep_feats = [i for i, n in enumerate(FEATURE_NAMES) if n not in drop]    # inputs removed on purpose
        self.keep_volume = [i for i, n in enumerate(VOLUME_NAMES) if n not in drop]
        self.keep_portfolio = [i for i, n in enumerate(PORTFOLIO_NAMES) if n not in drop]
        self.nf = len(self.keep_feats)
        # optional extra inputs, between 0 and 1: time before the next election / the next Spooky Festival
        timers = ([minutes_to_election] if election else []) + ([minutes_to_spooky] if spooky else [])
        self.countdown = {n: np.stack([f(d.ts) / PERIOD_MIN for f in timers], axis=1).astype(np.float32)
                          for n, d in items.items()} if timers else None
        self.volume_inputs = volume_inputs  # optional extra inputs: recent real volume bought and sold
        n_volume = 0
        if volume_inputs:
            assert all(d.volume_feats is not None for d in items.values()), "load the items with real_flow=True"
            n_volume = len(self.keep_volume)
        self.observation_space = spaces.Box(-np.inf, np.inf, (self.nf + len(self.keep_portfolio) + len(timers) + n_volume,), np.float32)
        self.action_space = spaces.Discrete(N_ACTIONS)
        self.ranges = {n: d.split_range(split) for n, d in items.items()}

    #reset (everything in the name)
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        options = options or {}
        if "seed" in options or seed is not None:
            self.rng = np.random.default_rng(options.get("seed", seed))
        name = options.get("item") or self.names[self.rng.integers(len(self.names))] #in this code we are only trading ONE item (multiples items coming later)
        self.data = self.items[name]
        lowest_ind, highest_ind = self.ranges[name]
        lowest_ind += 2016  # keep a week of warm-up history inside the split
        self.t0 = options.get("start") if options.get("start") is not None else int(self.rng.integers(lowest_ind, highest_ind - self.horizon - 1))
        self.t = self.t0
        self.cash = self.capital
        self.inv = 0.0                      # free units
        self.avg_cost = 0.0
        self.buy_rem, self.buy_px, self.buy_top = 0.0, 0.0, False
        self.sell_rem, self.sell_px, self.sell_top = 0.0, 0.0, False
        self.eq = self.capital
        self.n_trades = 0
        self.fill_log = []                  # (t, side, qty, price) for visualisation later
        return self._obs(), {"item": name, "start": self.t0}

    #helpers
    def _equity(self, bid):
        return self.cash + self.buy_rem * self.buy_px*(1+TAX) + (self.inv + self.sell_rem) * bid * (1 - TAX) #can be improve to ancipate dumping of stocks, comming later

    @property
    def inv_total(self):
        return self.inv + self.sell_rem

    def top_prices(self, t=None):
        t = self.t if t is None else t
        bid, ask = self.data.bid[t], self.data.ask[t]
        return round(min(bid + TICK, ask - TICK), 1), round(max(ask - TICK, bid + TICK), 1) #avoid conflicts (should never happen anyway, tax too big)

    def net_margin(self):
        """Net return of a top-of-book flip at the current prices (after tax)."""
        b, s = self.top_prices()
        return s * (1 - TAX) / (b *(1+TAX)) - 1  #Yes the tax is everywhere :')

    def _obs(self):
        data, t = self.data, self.t #t = current step (like 25002th 5min increment since the beginning)
        bid, ask = data.bid[t], data.ask[t]
        capital = self.capital #capital is the value we have at the START not the current cash
        units_aff = capital / ask
        liq = np.log10(units_aff / max(data.flow_sell[t], 1.0))  # how big is our size vs market flow
        basis = np.clip(bid * (1 - TAX) / (self.avg_cost) - 1, -1, 1) if self.inv_total > 0 else 0.0
        p = np.array([
            self.cash / capital, # %cash
            self.buy_rem * self.buy_cost(self.buy_px) / capital, #how many stuck in buy order
            self.inv * bid / capital, #amount we have right know in materials in buy order
            self.sell_rem * bid / capital, #sell but insta sell
            np.clip(self.buy_px / bid - 1, -1, 1) * 10 if self.buy_rem > 0 else 0.0, #how far are our orders from current top one
            np.clip(self.sell_px / ask - 1, -1, 1) * 10 if self.sell_rem > 0 else 0.0,#same for sell
            float(self.buy_rem > 0 and self.buy_top and self.buy_px >= bid),#are we top ? Yes no
            float(self.sell_rem > 0 and self.sell_top and self.sell_px <= ask),#same sell
            basis * 10,#what if we buy sell now ?
            liq,
            (self.t - self.t0) / self.horizon, #how close are we from the end ?
        ], dtype=np.float32)
        obs = np.concatenate([data.feats[t][self.keep_feats], p[self.keep_portfolio]])
        if self.countdown is not None:
            obs = np.concatenate([obs, self.countdown[data.name][t]])
        if self.volume_inputs:
            obs = np.concatenate([obs, data.volume_feats[t][self.keep_volume]])   # row t: traded up to now, never the next step
        return obs

    def _cancel_buy(self):
        self.cash += self.buy_rem * self.buy_px*(1+TAX)
        self.buy_rem = 0.0

    def _cancel_sell(self):
        self.inv += self.sell_rem
        self.sell_rem = 0.0

    def _add_inventory(self, q, px):
        tot = self.inv_total
        self.avg_cost = (self.avg_cost * tot + q * px) / (tot + q) if tot + q > 0 else 0.0#how much did we pay on avg
        self.inv += q

    @staticmethod
    def buy_cost(px):
        return px * (1 + TAX)

    def _place_buy(self, px, force_top):
        if self.buy_rem > 0:
            if abs(self.buy_px - px) < 1e-9 or (force_top and self.buy_top and self.buy_px >= self.data.bid[self.t]):
                return  # already resting at the right place: keep queue priority
            self._cancel_buy()
        q = np.floor(self.cash / (self.buy_cost(px))) #we buy everything we can... should try a better approach with deterministic value
        if q >= 1:
            self.cash -= q * self.buy_cost(px)
            self.buy_rem, self.buy_px, self.buy_top = q, px, force_top

    def _place_sell(self, px, force_top):
        if self.sell_rem > 0:
            if abs(self.sell_px - px) < 1e-9 or (force_top and self.sell_top and self.sell_px <= self.data.ask[self.t]):
                return
            self._cancel_sell()
        if self.inv >= 1:
            self.sell_rem, self.sell_px, self.sell_top = self.inv, px, force_top
            self.inv = 0.0

    def _act(self, a):
        data, t = self.data, self.t
        bid, ask = data.bid[t], data.ask[t]
        btop, stop = self.top_prices()
        if a == A_BUY_TOP:
            self._place_buy(btop, True)
        elif a == A_BUY_PASSIVE:
            self._place_buy(round(min(bid * (1 - self.passive), btop), 1), False)
        elif a == A_CANCEL_BUY:
            self._cancel_buy()
        elif a == A_SELL_TOP:
            self._place_sell(stop, True)
        elif a == A_SELL_PASSIVE:
            self._place_sell(round(max(ask * (1 + self.passive), stop), 1), False)
        elif a == A_CANCEL_SELL:
            self._cancel_sell()
        elif a == A_INSTA_SELL and self.inv >= 1:
            slip = min(0.3, 0.5 * self.inv / max(data.bid_depth[t], 1.0))
            self.cash += self.inv * bid * (1 - slip) * (1 - TAX)
            self.fill_log.append((t, "insta_sell", self.inv, bid * (1 - slip)))
            self.inv = 0.0
            self.n_trades += 1
        elif a == A_INSTA_BUY:
            q0 = np.floor(self.cash / self.buy_cost(ask))
            slip = min(0.3, 0.5 * q0 / max(data.ask_depth[t], 1.0))
            px = ask * (1 + slip)
            q = np.floor(self.cash / self.buy_cost(px))
            if q >= 1:
                self.cash -= q * self.buy_cost(px)
                self._add_inventory(q, self.buy_cost(px))
                self.n_trades += 1
                self.fill_log.append((t, "insta_buy", q, px))

    # def _flow(self, lam):#don't like that at all, don't give proper modification
    #     if lam <= 0:
    #         return 0.0
    #     s = self.flow_sigma
    #     return float(self.rng.poisson(lam * np.exp(s * self.rng.standard_normal() - s * s / 2)))

    def _fills(self, bid1, ask1):
        data, t, rng = self.data, self.t, self.rng
        # units traded between t and t+1: the real volume if loaded, otherwise the weekly average
        if data.real_sell is None:
            sold, bought = data.flow_sell[t], data.flow_buy[t]
        else:
            sold, bought = data.real_sell[t + 1], data.real_buy[t + 1]
        if self.buy_rem > 0:

            #first modelisation too complicated, let's keep it simple

            #we are inhuman and keep undercutting him (not that hard for a bot)
            # if self.buy_top and rng.random() < self.p_undercut:
            #     self.buy_top = False                      # a competitor undercut us
            # if self.buy_top and self.buy_px < bid1:
            #     self.buy_top = False                      # market bid moved above us
            # if self.buy_top:
            #     share = rng.uniform(*self.share_top)
            # elif min(data.bid[t], bid1) <= self.buy_px:      # market traded through our price
            #     share = rng.uniform(*self.share_cross)
            # else:
            #     share = 0.0

            if self.buy_rem > 0 and min(data.bid[t], bid1) <= self.buy_px:
                share = np.clip(rng.normal(self.fill_share, 0.15), 0.0, 1.0)#the ratio we are going to keep (on avg 0.5)
                f = min(self.buy_rem, float(rng.poisson(sold * share))) #I believe in claude about the modelisation with poisson
                if f > 0:
                    self.buy_rem -= f
                    self._add_inventory(f, self.buy_cost(self.buy_px))
                    self.n_trades += 1
                    self.fill_log.append((t + 1, "buy", f, self.buy_px))
        if self.sell_rem > 0:
            # if self.sell_top and rng.random() < self.p_undercut:
            #     self.sell_top = False
            # if self.sell_top and self.sell_px > ask1:
            #     self.sell_top = False
            # if self.sell_top:
            #     share = rng.uniform(*self.share_top)
            # elif max(data.ask[t], ask1) >= self.sell_px:
            #     share = rng.uniform(*self.share_cross)
            # else:
            #     share = 0.0
            if self.sell_rem > 0 and max(data.ask[t], ask1) >= self.sell_px:
                share = np.clip(rng.normal(self.fill_share, 0.15), 0.0, 1.0)
                f = min(self.sell_rem, float(rng.poisson(bought * share)))
                if f > 0:
                    self.sell_rem -= f
                    self.cash += f * self.sell_px * (1 - TAX)
                    self.n_trades += 1
                    self.fill_log.append((t + 1, "sell", f, self.sell_px))

    # ------------------------------------------------------------------ step
    def step(self, a):
        self._act(int(a))
        data, n = self.data, self.t + 1
        if data.valid[n]:
            self._fills(data.bid[n], data.ask[n])
        self.t = n
        eq = self._equity(data.bid[n])
        reward = (eq - self.eq) / self.capital * 100.0  # percent of starting capital
        self.eq = eq
        done = self.t - self.t0 >= self.horizon
        info = {}
        if done:
            info = {"final_return_pct": (eq / self.capital - 1) * 100, "n_trades": self.n_trades,
                    "item": data.name, "start": self.t0}
        return self._obs(), reward, False, done, info
