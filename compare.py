"""Held-out TEST comparison: PPO vs heuristics on identical episodes (same item, month, fill randomness)."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bazaar_rl.baselines import make_strategies
from bazaar_rl.data import load_all
from bazaar_rl.env import BazaarEnv
from bazaar_rl.evaluate import make_episodes, run_ppo, run_rule

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="test")
ap.add_argument("--per-item", type=int, default=10)
ap.add_argument("--model", default="best")
a = ap.parse_args()

items = load_all()
eps = make_episodes(items, a.split, a.per_item, seed=2026)
res = {n: run_rule(p, items, a.split, eps) for n, p in make_strategies().items()}

m = Path("models")
venv = VecNormalize.load(m / f"{a.model}_vecnorm.pkl", DummyVecEnv([lambda: BazaarEnv(items, a.split)]))
venv.training = False
res["PPO agent"] = run_ppo(PPO.load(m / f"{a.model}_model"), venv, items, a.split, eps)

summ = pd.DataFrame({n: {"mean %/month": d.return_pct.mean(), "median %/month": d.return_pct.median(),
                         "std": d.return_pct.std(), "worst": d.return_pct.min(),
                         "% months > 0": (d.return_pct > 0).mean() * 100, "trades/month": d.n_trades.mean()}
                     for n, d in res.items()}).T.round(1)
print(f"\n=== {a.split.upper()} set: {len(eps)} episodes ({a.per_item} random months x {len(items)} items) ===")
print(summ.to_string())
per_item = pd.DataFrame({n: d.groupby("item").return_pct.mean() for n, d in res.items()}).round(1)
print("\nMean monthly return % by item:\n", per_item.to_string())

ppo = res["PPO agent"].return_pct.to_numpy()
rng = np.random.default_rng(0)
print("\nPPO vs each baseline (mean monthly return; 95% bootstrap CI of the relative improvement, paired by episode):")
for n, d in res.items():
    if n == "PPO agent":
        continue
    b = d.return_pct.to_numpy()
    if abs(b.mean()) < 1e-9:
        continue
    idx = rng.integers(0, len(b), (4000, len(b)))
    rel = (ppo[idx].mean(1) - b[idx].mean(1)) / np.abs(b[idx].mean(1)) * 100
    print(f"  vs {n:38s} {b.mean():7.1f}% -> {ppo.mean():7.1f}%   improvement {(ppo.mean()-b.mean())/abs(b.mean())*100:+7.1f}%  "
          f"[{np.percentile(rel, 2.5):+.0f}%, {np.percentile(rel, 97.5):+.0f}%]")

Path("results").mkdir(exist_ok=True)
summ.to_csv(f"results/summary_{a.split}.csv"); per_item.to_csv(f"results/per_item_{a.split}.csv")
fig, ax = plt.subplots(1, 2, figsize=(14, 5))
per_item.plot.bar(ax=ax[0], width=0.85); ax[0].set_ylabel("mean monthly return (%)"); ax[0].set_title(f"By item ({a.split})")
ax[0].legend(fontsize=7); ax[0].tick_params(axis="x", labelsize=7)
ax[1].boxplot([d.return_pct for d in res.values()], tick_labels=[n.replace(" + ", "\n+ ").replace(" (", "\n(") for n in res], showfliers=False)
ax[1].set_ylabel("monthly return (%)"); ax[1].set_title("Distribution over episodes"); ax[1].tick_params(axis="x", labelsize=7)
plt.tight_layout(); plt.savefig(f"results/comparison_{a.split}.png", dpi=130)
