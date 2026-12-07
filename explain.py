"""What drives the agent's decisions?

1. Permutation importance on decisions: shuffle one input over real visited states and measure how much the
   policy's action probabilities change (heatmap: input x action).
2. Group ablation on returns: neutralise a group of inputs (set to the training mean) during whole episodes and
   measure the drop in monthly return.

  python3 explain.py            -> results/explain_decisions.png, results/explain_ablation.png (+ csv)
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from bazaar_rl.data import FEATURE_NAMES, load_all
from bazaar_rl.env import N_ACTIONS, BazaarEnv
from bazaar_rl.evaluate import make_episodes
from visualize import ACTION_NAMES, load_ppo

PORTFOLIO_NAMES = ["cash_frac", "buy_order_value", "free_inventory", "sell_order_value", "buy_px_vs_bid",
                   "sell_px_vs_ask", "buy_is_top", "sell_is_top", "unrealised_pnl", "size_vs_liquidity", "time_in_episode"]
NAMES = FEATURE_NAMES + PORTFOLIO_NAMES
GROUPS = {
    "calendar (hour, weekday)": ["hour_sin", "hour_cos", "dow_sin", "dow_cos"],
    "spread / margin": ["log_spread", "log_net_margin", "spread_vs_week"],
    "short momentum (ret 5m-1h)": ["ret_1", "ret_6", "ret_12"],
    "long momentum (ret 6h-1w)": ["ret_72", "ret_288", "ret_2016"],
    "mean reversion (dev vs avg)": ["dev_288", "dev_2016"],
    "volatility": ["vol_144", "vol_2016", "vol_ratio"],
    "flows / depth / order counts": ["flow_imbalance", "depth_imbalance", "ask_depth_weeks", "bid_depth_weeks",
                                     "buy_orders_rel", "sell_orders_rel"],
    "own orders state": ["buy_order_value", "sell_order_value", "buy_px_vs_bid", "sell_px_vs_ask", "buy_is_top", "sell_is_top"],
    "own inventory / cash / P&L": ["cash_frac", "free_inventory", "unrealised_pnl", "size_vs_liquidity", "time_in_episode"],
}


def probs(model, x):
    with torch.no_grad():
        t = torch.as_tensor(x, dtype=torch.float32)
        return model.policy.get_distribution(t).distribution.probs.numpy()


def collect_states(items, split, episodes, model, venv, every=6):
    """Visit states by following the agent; keep every `every`-th normalised observation."""
    env = BazaarEnv(items, split)
    out, acts = [], []
    for ep in episodes:
        obs, _ = env.reset(options=ep)
        done, k = False, 0
        while not done:
            x = venv.normalize_obs(obs[None])
            a = int(model.predict(x, deterministic=True)[0][0])
            if k % every == 0:
                out.append(x[0]); acts.append(a)
            obs, _, _, done, _ = env.step(a)
            k += 1
    return np.array(out), np.array(acts)


def permutation_importance(model, X, seed=0):
    rng = np.random.default_rng(seed)
    base = probs(model, X)
    base_act = base.argmax(1)
    heat = np.zeros((X.shape[1], N_ACTIONS))
    flip = np.zeros(X.shape[1])
    for j in range(X.shape[1]):
        Xp = X.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        p = probs(model, Xp)
        heat[j] = np.abs(p - base).mean(0)
        flip[j] = (p.argmax(1) != base_act).mean()
    return heat, flip


def run_ablation(items, split, episodes, model, venv, masked_idx):
    """Mean monthly return when the given observation indices are set to their training mean (0 after normalisation)."""
    rets = []
    for i in range(0, len(episodes), 20):
        chunk = episodes[i:i + 20]
        envs = [BazaarEnv(items, split) for _ in chunk]
        obs = np.stack([e.reset(options=ep)[0] for e, ep in zip(envs, chunk)])
        active = list(range(len(chunk)))
        while active:
            x = venv.normalize_obs(obs[active])
            if masked_idx:
                x[:, masked_idx] = 0.0
            acts = model.predict(x, deterministic=True)[0]
            nxt = []
            for k, a in zip(active, acts):
                o, _, _, done, info = envs[k].step(int(a))
                obs[k] = o
                if done:
                    rets.append(info["final_return_pct"])
                else:
                    nxt.append(k)
            active = nxt
    return float(np.mean(rets))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--per-item", type=int, default=2)
    ap.add_argument("--model", default="best")
    a = ap.parse_args()
    items = load_all()
    model, venv = load_ppo(items, a.split, a.model)
    eps = make_episodes(items, a.split, a.per_item, seed=11)
    Path("results").mkdir(exist_ok=True)

    print("collecting visited states...", flush=True)
    X, acts = collect_states(items, a.split, eps, model, venv)
    heat, flip = permutation_importance(model, X)
    df = pd.DataFrame(heat, index=NAMES, columns=ACTION_NAMES)
    df["actions_changed_%"] = flip * 100
    df = df.sort_values("actions_changed_%", ascending=False)
    df.round(4).to_csv("results/explain_decisions.csv")
    print("\nTop inputs by % of decisions that change when the input is shuffled:")
    print(df["actions_changed_%"].head(15).round(1).to_string())

    fig, ax = plt.subplots(1, 2, figsize=(17, 8), gridspec_kw={"width_ratios": [1, 1.6]})
    top = df.head(20)
    ax[0].barh(top.index[::-1], top["actions_changed_%"][::-1],
               color=["tab:orange" if n in PORTFOLIO_NAMES else "tab:blue" for n in top.index[::-1]])
    ax[0].set_xlabel("% of decisions that change when this input is shuffled")
    ax[0].set_title("Input importance (blue = market data, orange = own portfolio state)")
    h = top[ACTION_NAMES]
    im = ax[1].imshow(h.values, aspect="auto", cmap="viridis")
    ax[1].set_xticks(range(N_ACTIONS)); ax[1].set_xticklabels(ACTION_NAMES, rotation=40, ha="right")
    ax[1].set_yticks(range(len(h))); ax[1].set_yticklabels(h.index)
    ax[1].set_title("Mean |change in action probability| per action"); plt.colorbar(im, ax=ax[1])
    plt.tight_layout(); plt.savefig("results/explain_decisions.png", dpi=120)

    print("\ngroup ablation (monthly return, %):", flush=True)
    base = run_ablation(items, a.split, eps, model, venv, [])
    rows = [("full model", base)]
    for g, names in GROUPS.items():
        r = run_ablation(items, a.split, eps, model, venv, [NAMES.index(n) for n in names])
        rows.append((g, r))
        print(f"  without {g:32s} {r:8.1f}%  (delta {r - base:+7.1f})", flush=True)
    ab = pd.DataFrame(rows, columns=["removed", "return_pct"]).set_index("removed")
    ab["delta"] = ab.return_pct - base
    ab.round(1).to_csv("results/explain_ablation.csv")
    fig, ax = plt.subplots(figsize=(9, 5))
    ab.drop("full model").delta.sort_values().plot.barh(ax=ax, color="tab:red")
    ax.set_xlabel(f"change in mean monthly return (%) vs full model ({base:.0f}%)")
    ax.set_title("What happens when a group of inputs is neutralised?")
    plt.tight_layout(); plt.savefig("results/explain_ablation.png", dpi=120)
    print("saved results/explain_*.png")
