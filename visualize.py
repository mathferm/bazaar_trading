"""Visualise what the trained agent does.

  python3 visualize.py --item GRIFFIN_FEATHER                  # one 30-day month, PPO vs best heuristic
  python3 visualize.py --item GRIFFIN_FEATHER --zoom-days 2    # first 2 days: see individual orders and fills
  python3 visualize.py --behaviour                             # aggregate behaviour over many episodes
Images go to results/.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bazaar_rl.baselines import Flipper
from bazaar_rl.data import TAX, load_all
from bazaar_rl.env import N_ACTIONS, BazaarEnv
from bazaar_rl.evaluate import make_episodes

ACTION_NAMES = ["wait", "buy@top", "buy passive", "cancel buy", "sell@top", "sell passive",
                "cancel sell", "INSTA sell", "INSTA buy"]
SPD = 288  # steps per day
FILL_STYLE = {"buy": ("^", "green", 16), "sell": ("v", "red", 16),
              "insta_buy": ("P", "darkgreen", 70), "insta_sell": ("X", "darkred", 70)}


def load_ppo(items, split, name="best"):
    m = Path("models")
    venv = VecNormalize.load(m / f"{name}_vecnorm.pkl", DummyVecEnv([lambda: BazaarEnv(items, split)]))
    venv.training = False
    return PPO.load(m / f"{name}_model"), venv


def rollout(items, split, ep, policy):
    """policy(env, obs) -> action. Returns per-step DataFrame, fill log, final info."""
    env = BazaarEnv(items, split)
    obs, _ = env.reset(options=ep)
    rows, done = [], False
    while not done:
        a = int(policy(env, obs))
        t = env.t
        eff = {7: env.inv >= 1, 8: env.cash >= env.d.ask[t], 3: env.buy_rem > 0, 6: env.sell_rem > 0,
               4: env.inv + env.sell_rem >= 1, 5: env.inv + env.sell_rem >= 1, 1: env.cash + env.buy_rem * env.buy_px >= env.d.ask[t],
               2: env.cash + env.buy_rem * env.buy_px >= env.d.ask[t]}.get(a, True)
        rows.append(dict(t=t, effective=bool(eff), ts=env.d.ts[t], bid=env.d.bid[t], ask=env.d.ask[t], action=a, equity=env.eq,
                         inv_val=env.inv_total * env.d.bid[t] * (1 - TAX),
                         buy_px=env.buy_px if env.buy_rem > 0 else np.nan,
                         sell_px=env.sell_px if env.sell_rem > 0 else np.nan))
        obs, _, _, done, info = env.step(a)
    df = pd.DataFrame(rows)
    df["equity_pct"] = (df.equity / env.capital - 1) * 100
    fills = pd.DataFrame(env.fill_log, columns=["t", "side", "qty", "px"])
    return df, fills, info


def draw_book(ax, df, fills, t0, lo, n):
    d = df.iloc[lo:n]
    ax.plot(d.ts, d.ask, color="tab:red", lw=.8, alpha=.6, label="ask (instant buy)")
    ax.plot(d.ts, d.bid, color="tab:green", lw=.8, alpha=.6, label="bid (instant sell)")
    ax.plot(d.ts, d.buy_px, color="green", lw=1.6, ls=":", label="our buy order")
    ax.plot(d.ts, d.sell_px, color="red", lw=1.6, ls=":", label="our sell order")
    ts = df.ts.to_numpy()
    f = fills[(fills.t - t0 >= lo) & (fills.t - t0 < n)]
    for side, (mk, c, s) in FILL_STYLE.items():
        g = f[f.side == side]
        if len(g):
            ax.scatter(ts[(g.t - t0).to_numpy()], g.px, marker=mk, s=s, c=c, zorder=5, alpha=.8, label=f"{side.replace('_', ' ')} fill")
    ax.legend(ncol=4, fontsize=6, loc="upper left")


def plot_episode(items, a, ppo, heur):
    ep = make_episodes({a.item: items[a.item]}, a.split, 1, seed=a.seed)[0]
    if a.start is not None:
        ep["start"] = a.start
    t0 = ep["start"]
    df, fills, info = rollout(items, a.split, ep, ppo)
    df2, _, info2 = rollout(items, a.split, ep, heur)   # same month, same fill randomness
    lo = int((a.zoom_from or 0) * SPD)
    n = len(df) if a.zoom_days is None else lo + int(a.zoom_days * SPD)

    fig = plt.figure(figsize=(16, 14))
    gs = fig.add_gridspec(5, 2, height_ratios=[2.2, 1, 1.4, 1.2, 1.2], hspace=.5)
    ax_p = fig.add_subplot(gs[0, :]); ax_i = fig.add_subplot(gs[1, :], sharex=ax_p); ax_e = fig.add_subplot(gs[2, :], sharex=ax_p)
    draw_book(ax_p, df, fills, t0, lo, n)
    ax_p.set_title(f"PPO agent: price, our resting orders and fills ({'zoom ' + str(a.zoom_days) + ' days from day ' + str(a.zoom_from or 0) if a.zoom_days else '30 days'})")
    ax_i.fill_between(df.ts[lo:n], df.inv_val[lo:n] / 1e6, color="tab:blue", alpha=.5, label="PPO")
    ax_i.plot(df2.ts[lo:n], df2.inv_val[lo:n] / 1e6, color="tab:orange", lw=.8, label="heuristic")
    ax_i.set_ylabel("inventory value (M coins)"); ax_i.legend(fontsize=7)
    ax_e.plot(df.ts[lo:n], df.equity_pct[lo:n], color="tab:blue", label=f"PPO ({info['final_return_pct']:.0f}% final)")
    ax_e.plot(df2.ts[lo:n], df2.equity_pct[lo:n], color="tab:orange", label=f"margin flipper + stop-loss ({info2['final_return_pct']:.0f}% final)")
    ax_e.axhline(0, color="k", lw=.5); ax_e.set_ylabel("return (%)"); ax_e.legend(); ax_e.set_title("Equity (same market, same fill randomness)")

    ax_a = fig.add_subplot(gs[3, 0]); ax_h = fig.add_subplot(gs[3, 1])
    eff = df[df.effective].action.value_counts().reindex(range(N_ACTIONS), fill_value=0) / len(df) * 100
    noop = df[~df.effective].action.value_counts().reindex(range(N_ACTIONS), fill_value=0) / len(df) * 100
    ax_a.bar(range(N_ACTIONS), eff.values, label="effective"); ax_a.bar(range(N_ACTIONS), noop.values, bottom=eff.values, color="lightgray", label="no-op (invalid)")
    ax_a.legend(fontsize=7)
    ax_a.set_xticks(range(N_ACTIONS)); ax_a.set_xticklabels(ACTION_NAMES, rotation=40, ha="right", fontsize=7)
    ax_a.set_ylabel("% of steps"); ax_a.set_title("PPO action usage (whole month)")
    hours = pd.to_datetime(df.ts[(df.action != 0) & df.effective]).dt.hour
    ax_h.hist(hours, bins=24, range=(0, 24)); ax_h.set_title("PPO effective actions by hour (UTC)"); ax_h.set_xlabel("hour")

    ax_s = fig.add_subplot(gs[4, :])
    ax_s.plot(df.ts, (df.ask / df.bid - 1) * 100, lw=.6, color="gray"); ax_s.set_ylabel("spread (%)")
    ax2 = ax_s.twinx()
    ax2.plot(df.ts, df.action.isin([1, 2]).astype(float).rolling(SPD).mean() * 100, color="green", lw=1, label="buy-order actions")
    ax2.plot(df.ts, df.action.isin([4, 5]).astype(float).rolling(SPD).mean() * 100, color="red", lw=1, label="sell-order actions")
    ax2.set_ylabel("% of steps (1-day avg)"); ax2.legend(fontsize=7, loc="upper right")
    ax_s.set_title("Does the agent react to the spread?")
    fig.suptitle(f"{a.item}: {pd.Timestamp(df.ts.iloc[0]).date()} to {pd.Timestamp(df.ts.iloc[-1]).date()} ({a.split} split)", y=.94)
    out = f"results/episode_{a.item}{'_zoom' if a.zoom_days else ''}.png"
    fig.savefig(out, dpi=120, bbox_inches="tight"); print("saved", out)


def behaviour(items, a, ppo, heur):
    """Aggregate over 2 months x all items: action mix, hour / weekday effects, exposure."""
    recs = []
    for ep in make_episodes(items, a.split, 2, seed=5):
        for who, pol in (("PPO", ppo), ("heuristic", heur)):
            df, _, info = rollout(items, a.split, ep, pol)
            df["who"], df["item"] = who, ep["item"]
            ts = pd.to_datetime(df.ts)
            df["hour"], df["dow"] = ts.dt.hour, ts.dt.dayofweek
            df["ret"] = df.equity.diff().fillna(0) / 1e8 * 100
            recs.append(df)
            print(f"{ep['item']:24s} {who:9s} {info['final_return_pct']:7.1f}%", flush=True)
    d = pd.concat(recs)
    fig, ax = plt.subplots(2, 3, figsize=(17, 9))
    mix = d[d.effective].groupby("who").action.value_counts(normalize=True).unstack(0).reindex(range(N_ACTIONS)).fillna(0) * 100
    mix.index = ACTION_NAMES
    mix.drop("wait").plot.bar(ax=ax[0, 0]); ax[0, 0].set_title("Action mix (% of steps, excl. wait)")
    for who, g in d.groupby("who"):
        g.groupby("hour").ret.mean().mul(SPD).plot(ax=ax[0, 1], label=who)
        g.groupby("dow").ret.mean().mul(SPD).plot(ax=ax[0, 2], label=who, marker="o")
    ax[0, 1].set_title("Mean return by hour of day (UTC), % of capital per day-equivalent"); ax[0, 1].legend(); ax[0, 1].set_xlabel("hour")
    ax[0, 2].set_title("Mean return by weekday (0=Mon), % per day-equivalent"); ax[0, 2].legend()
    d["inv_frac"] = d.inv_val / 1e8
    d.groupby(["item", "who"]).inv_frac.mean().unstack().plot.bar(ax=ax[1, 0]); ax[1, 0].set_title("Mean inventory (fraction of capital)")
    ax[1, 0].tick_params(axis="x", labelsize=6)
    (d.assign(h=d.inv_val > 0).groupby(["item", "who"]).h.mean().unstack() * 100).plot.bar(ax=ax[1, 1])
    ax[1, 1].set_title("% of time holding inventory"); ax[1, 1].tick_params(axis="x", labelsize=6)
    p = d[d.who == "PPO"].copy()
    p["spread"] = (p.ask / p.bid - 1) * 100
    p["bin"] = pd.cut(p.spread, [0, 1, 2, 3, 4, 6, 8, 12, 20, 100])
    p.groupby("bin", observed=True).action.apply(lambda s: s.isin([1, 2]).mean() * 100).plot.bar(ax=ax[1, 2])
    ax[1, 2].set_title("PPO: P(buy-order action) by spread bucket (%)"); ax[1, 2].set_xlabel("spread %")
    plt.tight_layout(); fig.savefig("results/behaviour.png", dpi=120); print("saved results/behaviour.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--item", default="GRIFFIN_FEATHER")
    ap.add_argument("--split", default="test")
    ap.add_argument("--start", type=int, default=None, help="row index of the episode start")
    ap.add_argument("--seed", type=int, default=1, help="picks which random month")
    ap.add_argument("--zoom-days", type=float, default=None, help="only show N days")
    ap.add_argument("--zoom-from", type=float, default=None, help="day offset where the zoom starts")
    ap.add_argument("--model", default="best")
    ap.add_argument("--behaviour", action="store_true")
    a = ap.parse_args()
    items = load_all()
    model, venv = load_ppo(items, a.split, a.model)
    ppo = lambda env, obs: model.predict(venv.normalize_obs(obs[None]), deterministic=True)[0][0]
    flip = Flipper(min_margin=0.02, stop_loss=0.05)
    heur = lambda env, obs: flip(env)
    Path("results").mkdir(exist_ok=True)
    behaviour(items, a, ppo, heur) if a.behaviour else plot_episode(items, a, ppo, heur)
