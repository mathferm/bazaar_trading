"""One PPO agent that trades the 10 items together with one shared capital (see bazaar_rl/portfolio_env.py).

    python3 train_portfolio.py                          # train, then compare on the test period
    python3 train_portfolio.py --steps 20000            # quick test
    python3 train_portfolio.py --per-item               # one decision per item at every step (other folders)
    python3 train_portfolio.py --per-item --ent-coef 0.003 --lr-decay --tag _v2   # other settings, other folders
    python3 train_portfolio.py --per-item --shared-inputs --tag _s   # 164 inputs: common inputs written once
    python3 train_portfolio.py --per-item --capital 1e9 --tag _1b   # 1 billion coins
    python3 train_portfolio.py --per-item --resume-from models_portfolio_per_item --tag _v3   # continue an old model
    python3 train_portfolio.py --eval-only              # only the comparison, with the saved model
    python3 train_portfolio.py --eval-only --vs-single  # also compare to the 10 single-item agents

Models in models_portfolio/, results in results_portfolio/ (the other models are not touched).
Compared on the same months:  equal split baseline  |  this agent  |  (optional) 10 single-item agents.
The two others receive capital / 10 per item and may act on every item at every step.
"""
import argparse
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bazaar_rl.baselines import make_strategies
from bazaar_rl.data import ITEMS, MINIMAL_DROP, load_all
from bazaar_rl.env import BazaarEnv
from bazaar_rl.evaluate import run_ppo, run_rule
from bazaar_rl.portfolio_env import ORDERS, QUANTITIES, PortfolioData, PortfolioEnv, decisions, make_episodes

ROOT = Path(__file__).parent
MODELS, RESULTS = ROOT / "models_portfolio", ROOT / "results_portfolio"
SINGLE_MODELS = ROOT / "models_election_realflow_volume_minimal"      # the 20-input agents, one per item
ENV_KW = {}                                  # extra arguments of PortfolioEnv, set from the command line
GROUPS = ["wait", "buy at top", "sell at top", "cancel buy", "cancel sell"]


def run_portfolio(model, vecnorm, data, split, episodes, n_par=10, per_item=False):
    """Batched deterministic rollout. Returns the return of each month and the share of each kind of action."""
    rows = []
    for i in range(0, len(episodes), n_par):
        chunk = episodes[i:i + n_par]
        envs = [PortfolioEnv(data, split, per_item=per_item, **ENV_KW) for _ in chunk]
        obs = np.stack([e.reset(options=ep)[0] for e, ep in zip(envs, chunk)])
        counts, quantity = np.zeros((len(chunk), len(GROUPS))), [[] for _ in chunk]
        active = list(range(len(chunk)))
        while active:
            acts, _ = model.predict(vecnorm.normalize_obs(obs[active]), deterministic=True)
            nxt = []
            for k, a in zip(active, acts):
                for _, order, q in decisions(a, len(data.names), per_item):
                    counts[k, order + 1] += 1                                   # same order as GROUPS
                    if order == 0:
                        quantity[k].append(envs[k].quantities[q])
                o, r, _, done, info = envs[k].step(a)
                obs[k] = o
                if done:
                    rows.append({**chunk[k], "return_pct": info["final_return_pct"], "n_trades": info["n_trades"],
                                 **dict(zip(GROUPS, 100 * counts[k] / counts[k].sum())),
                                 "mean buy quantity": float(np.mean(quantity[k])) if quantity[k] else np.nan})
                else:
                    nxt.append(k)
            active = nxt
    return pd.DataFrame(rows).sort_values("start").reset_index(drop=True)


class ValCallback(BaseCallback):
    def __init__(self, data, every, n_episodes, out_dir, per_item=False, first=False):
        super().__init__()
        self.per_item, self.first = per_item, first        # first: also validate before the first step
        self.data, self.every, self.out, self.best, self.last = data, every, out_dir, -1e9, 0
        self.eps = make_episodes(data, "val", n_episodes, seed=7)

    def _validate(self):
        self.last = self.num_timesteps
        t = time.time()
        df = run_portfolio(self.model, self.model.get_vec_normalize_env(), self.data, "val", self.eps, n_par=len(self.eps),
                           per_item=self.per_item)
        m = df.return_pct.mean()
        self.logger.record("val/mean_return_pct", m)
        print(f"[{self.num_timesteps:>10,}] val mean monthly return {m:7.1f}%  median {df.return_pct.median():7.1f}%  "
              f"trades {df.n_trades.mean():.0f}  wait {df['wait'].mean():.0f}%  ({time.time() - t:.0f}s)", flush=True)
        if m > self.best:
            self.best = m
            self.model.save(self.out / "best_model")
            self.model.get_vec_normalize_env().save(self.out / "best_vecnorm.pkl")

    def _on_training_start(self):
        if self.first:                                      # resumed model: its score is the one to beat
            self._validate()

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self._validate()
        return True

    def _on_training_end(self):
        if self.num_timesteps > self.last:
            self._validate()


def train(data, a):
    MODELS.mkdir(exist_ok=True)
    make_env = lambda i: PortfolioEnv(data, "train", seed=a.seed * 100 + i, per_item=a.per_item, **ENV_KW)
    lr = (lambda p: 3e-4 * max(p, 0.1)) if a.lr_decay else 3e-4
    if a.resume_from:
        src = ROOT / a.resume_from
        assert src.resolve() != MODELS.resolve(), "resume into another folder (use --tag) so that the old model is kept"
        venv = VecNormalize.load(src / f"{a.resume_which}_vecnorm.pkl", DummyVecEnv([lambda i=i: make_env(i) for i in range(a.n_envs)]))
        venv.training, venv.norm_reward = True, True
        model = PPO.load(src / f"{a.resume_which}_model", env=venv, device="cpu", seed=a.seed,
                         custom_objects={"learning_rate": lr, "lr_schedule": lr if callable(lr) else (lambda p: lr),
                                         "ent_coef": a.ent_coef})
        print(f"resumed from {src / (a.resume_which + '_model')}  (new run of {a.steps:,} steps)", flush=True)
    else:
        venv = VecNormalize(DummyVecEnv([lambda i=i: make_env(i) for i in range(a.n_envs)]), gamma=0.999)
        model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=1024, n_epochs=5, gamma=0.999, gae_lambda=0.95,
                    learning_rate=lr, ent_coef=a.ent_coef, clip_range=0.2, seed=a.seed, verbose=0,
                    policy_kwargs=dict(net_arch=[512, 512]))
    model.learn(a.steps, callback=ValCallback(data, a.val_every, 10, MODELS, a.per_item, first=bool(a.resume_from)))
    model.save(MODELS / "last_model")
    venv.save(MODELS / "last_vecnorm.pkl")


def baseline_equal_split(items, split, episodes, capital):
    """The margin flipper alone on each item with capital / n, averaged over the items."""
    rule = make_strategies()["margin flipper (>2%)"]
    returns, trades = [], []
    for name in items:
        eps = [{"item": name, **e} for e in episodes]
        d = run_rule(rule, {name: items[name]}, split, eps, capital=capital / len(items))
        returns.append(d.return_pct.to_numpy())
        trades.append(d.n_trades.to_numpy())
    return np.mean(returns, axis=0), np.sum(trades, axis=0)


def single_agents(items, split, episodes, capital):
    """The ten 20-input agents trained alone on their item, each with capital / n."""
    kw = {"election": True, "volume_inputs": True, "drop": MINIMAL_DROP, "capital": capital / len(items)}
    returns, trades = [], []
    for name in items:
        one = {name: items[name]}
        eps = [{"item": name, **e} for e in episodes]
        venv = VecNormalize.load(SINGLE_MODELS / name / "best_vecnorm.pkl", DummyVecEnv([lambda: BazaarEnv(one, split, **kw)]))
        venv.training = False
        d = run_ppo(PPO.load(SINGLE_MODELS / name / "best_model", device="cpu"), venv, one, split, eps,
                    n_par=len(eps), **kw).sort_values("start")
        returns.append(d.return_pct.to_numpy())
        trades.append(d.n_trades.to_numpy())
    return np.mean(returns, axis=0), np.sum(trades, axis=0)


def evaluate(data, items, a):
    episodes = make_episodes(data, a.split, a.eval_episodes, seed=2026)
    starts = sorted(e["start"] for e in episodes)
    venv = VecNormalize.load(MODELS / "best_vecnorm.pkl", DummyVecEnv([lambda: PortfolioEnv(data, a.split, per_item=a.per_item, **ENV_KW)]))
    venv.training = False
    ppo = run_portfolio(PPO.load(MODELS / "best_model", device="cpu"), venv, data, a.split, episodes,
                        per_item=a.per_item)
    assert list(ppo.start) == starts
    ordered = sorted(episodes, key=lambda e: e["start"])
    results = {"equal split baseline": baseline_equal_split(items, a.split, ordered, a.capital),
               "portfolio PPO": (ppo.return_pct.to_numpy(), ppo.n_trades.to_numpy())}
    if a.vs_single:
        results["10 single-item PPO"] = single_agents(items, a.split, ordered, a.capital)
    table = pd.DataFrame({n: {"mean %/month": r.mean(), "median %/month": np.median(r), "worst": r.min(),
                              "% months > 0": (r > 0).mean() * 100, "trades/month": t.mean()}
                          for n, (r, t) in results.items()}).T.round(1)
    table.index.name = "strategy"
    print(f"\n=== {a.split} set, {len(starts)} months, capital {a.capital / 1e6:,.0f}M shared by {len(items)} items ===\n{table.to_string()}")
    print("\nwhat the portfolio agent does (% of the 5-minute decisions)")
    print(ppo[GROUPS].mean().round(1).to_string(), f"\nmean share of the cash in a buy order: {ppo['mean buy quantity'].mean():.2f}")
    RESULTS.mkdir(exist_ok=True)
    table.to_csv(RESULTS / f"summary_{a.split}.csv")
    monthly = pd.DataFrame({"start": starts, **{n: r for n, (r, _) in results.items()}})
    monthly.round(1).to_csv(RESULTS / f"monthly_{a.split}.csv", index=False)
    ppo.round(1).to_csv(RESULTS / f"actions_{a.split}.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)
    ap.add_argument("--steps", type=int, default=10_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=500_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test")
    ap.add_argument("--eval-episodes", type=int, default=20)
    ap.add_argument("--eval-only", action="store_true", help="do not train, evaluate the saved model")
    ap.add_argument("--vs-single", action="store_true", help="also compare to the ten single-item agents (20 inputs)")
    ap.add_argument("--ent-coef", type=float, default=0.01, help="entropy bonus (lower = less random)")
    ap.add_argument("--lr-decay", action="store_true", help="learning rate 3e-4 falling linearly to 3e-5")
    ap.add_argument("--resume-from", default="", metavar="FOLDER",
                    help="continue from a saved model, e.g. models_portfolio_per_item (use --tag so it is kept)")
    ap.add_argument("--resume-which", choices=["best", "last"], default="best", help="which saved model to continue from")
    ap.add_argument("--shared-inputs", action="store_true",
                    help="write the hour, the cash and the election timer once (164 inputs instead of 200); "
                         "use the same flag to evaluate or resume such a model")
    ap.add_argument("--capital", type=float, default=100e6,
                    help="shared capital in coins, e.g. 1e9; use the same value to evaluate the model")
    ap.add_argument("--small-buys", action="store_true",
                    help="add buy sizes of 1, 2 and 5%% of the cash; use the same flag to evaluate or resume such a model")
    ap.add_argument("--tag", default="", help="added to the model and result folder names, e.g. _v2")
    ap.add_argument("--per-item", action="store_true",
                    help="one decision per item at every step (models_portfolio_per_item/, results_portfolio_per_item/)")
    a = ap.parse_args()
    ENV_KW["shared_inputs"] = a.shared_inputs
    ENV_KW["capital"] = a.capital
    if a.small_buys:
        ENV_KW["quantities"] = (0.01, 0.02, 0.05) + QUANTITIES
    if a.per_item:
        MODELS, RESULTS = ROOT / "models_portfolio_per_item", ROOT / "results_portfolio_per_item"
    MODELS, RESULTS = MODELS.with_name(MODELS.name + a.tag), RESULTS.with_name(RESULTS.name + a.tag)

    torch.set_num_threads(4)
    items = load_all(ITEMS, real_flow=True)
    data = PortfolioData(items)
    if not a.eval_only:
        t = time.time()
        train(data, a)
        print(f"trained in {(time.time() - t) / 60:.0f} min", flush=True)
    evaluate(data, items, a)
