"""Common-random-numbers evaluation of any policy on fixed (item, start, seed) episodes."""
import numpy as np
import pandas as pd

from .env import BazaarEnv


def make_episodes(items, split, per_item, horizon=30 * 288, seed=123):
    """Same episodes for every strategy: per_item random month starts for each item."""
    rng = np.random.default_rng(seed)
    eps = []
    for name, d in items.items():
        lo, hi = d.split_range(split)
        for start in rng.integers(lo + 2016, hi - horizon - 1, per_item):
            eps.append({"item": name, "start": int(start), "seed": int(rng.integers(1 << 30))})
    return eps


def run_rule(policy, items, split, episodes, horizon=30 * 288, **env_kw):
    env = BazaarEnv(items, split, horizon=horizon, **env_kw)
    rows = []
    for ep in episodes:
        obs, _ = env.reset(options=ep)
        done = False
        while not done:
            obs, r, _, done, info = env.step(policy(env))
        rows.append({**ep, "return_pct": info["final_return_pct"], "n_trades": info["n_trades"]})
    return pd.DataFrame(rows)


def run_ppo(model, vecnorm, items, split, episodes, horizon=30 * 288, n_par=10, **env_kw):
    """Batched deterministic rollout of a trained SB3 model on the given episodes."""
    rows = []
    for i in range(0, len(episodes), n_par):
        chunk = episodes[i:i + n_par]
        envs = [BazaarEnv(items, split, horizon=horizon, **env_kw) for _ in chunk]
        obs = np.stack([e.reset(options=ep)[0] for e, ep in zip(envs, chunk)])
        active = list(range(len(chunk)))
        while active:
            x = vecnorm.normalize_obs(obs[active]) if vecnorm is not None else obs[active]
            acts, _ = model.predict(x, deterministic=True)
            nxt = []
            for k, a in zip(active, acts):
                o, r, _, done, info = envs[k].step(int(a))
                obs[k] = o
                if done:
                    rows.append({**chunk[k], "return_pct": info["final_return_pct"], "n_trades": info["n_trades"]})
                else:
                    nxt.append(k)
            active = nxt
    return pd.DataFrame(rows)
