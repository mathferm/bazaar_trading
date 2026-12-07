import argparse, sys, time, traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize

from bazaar_rl.baselines import make_strategies
from bazaar_rl.data import COMPACT_DROP, ITEMS, MINIMAL_DROP, load_all
from bazaar_rl.env import BazaarEnv
from bazaar_rl.evaluate import make_episodes, run_ppo, run_rule

ROOT = Path(__file__).parent
# each variant (election input, spooky input, real traded volume) gets its own folders, the other models are kept.
# read from sys.argv so that the parallel workers (--jobs) use the same folders
SUFFIX = "".join(s for flag, s in (("--election", "_election"), ("--spooky", "_spooky"), ("--real-flow", "_realflow"))
                 if flag in sys.argv)
if "--real-flow" in sys.argv and "--no-volume-inputs" not in sys.argv:
    SUFFIX += "_volume"
if "--compact" in sys.argv:
    SUFFIX += "_compact"
if "--minimal" in sys.argv:
    SUFFIX += "_minimal"
MODELS = ROOT / f"models{SUFFIX}"
RESULTS = ROOT / f"results{SUFFIX}"


class ValCallback(BaseCallback):
    def __init__(self, items, every, per_item, out_dir, name, **env_kw):
        super().__init__()
        self.items, self.every, self.best, self.last = items, every, -1e9, 0
        self.out, self.name = out_dir, name
        self.env_kw = env_kw
        self.eps = make_episodes(items, "val", per_item, seed=7)

    def _validate(self):
        self.last = self.num_timesteps
        t = time.time()
        df = run_ppo(self.model, self.model.get_vec_normalize_env(), self.items, "val", self.eps, n_par=len(self.eps),
                     **self.env_kw)
        m = df.return_pct.mean()
        self.logger.record("val/mean_return_pct", m)
        print(f"{self.name} [{self.num_timesteps:>9,}] val mean monthly return {m:7.1f}%  "
              f"median {df.return_pct.median():7.1f}%  trades {df.n_trades.mean():.0f}  ({time.time()-t:.0f}s)", flush=True)
        if m > self.best:
            self.best = m
            self.model.save(self.out / "best_model")
            self.model.get_vec_normalize_env().save(self.out / "best_vecnorm.pkl")

    def _on_step(self):
        if self.num_timesteps - self.last >= self.every:
            self._validate()
        return True

    def _on_training_end(self):
        if self.num_timesteps > self.last:       # also give the final model a chance to be the best one
            self._validate()


def extra_inputs(a):
    return {"election": a.election, "spooky": a.spooky,
            "volume_inputs": a.real_flow and not a.no_volume_inputs,
            "drop": MINIMAL_DROP if a.minimal else COMPACT_DROP if a.compact else ()}


def train_item(item, items, a):
    out = MODELS / item                          # one folder per item
    out.mkdir(parents=True, exist_ok=True)
    (out / "last_model.zip").unlink(missing_ok=True)   # its presence means "training finished"
    venv = VecNormalize(DummyVecEnv([lambda i=i: BazaarEnv(items, "train", seed=a.seed * 100 + i, **extra_inputs(a)) for i in range(a.n_envs)]),
                        gamma=0.999)
    model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=1024, n_epochs=5, gamma=0.999, gae_lambda=0.95,
                learning_rate=3e-4, ent_coef=0.01, clip_range=0.2, seed=a.seed, verbose=0,
                policy_kwargs=dict(net_arch=[256, 256]), tensorboard_log=None)
    model.learn(a.steps, callback=ValCallback(items, a.val_every, per_item=10, out_dir=out, name=item,
                                              **extra_inputs(a)))
    model.save(out / "last_model"); venv.save(out / "last_vecnorm.pkl")


def evaluate_item(item, items, a):
    """Best checkpoint vs every baseline on identical episodes (same months, same fill randomness)."""
    out = MODELS / item
    eps = make_episodes(items, a.split, a.eval_episodes, seed=2026)
    res = {n: run_rule(p, items, a.split, eps) for n, p in make_strategies().items()}
    venv = VecNormalize.load(out / "best_vecnorm.pkl", DummyVecEnv([lambda: BazaarEnv(items, a.split, **extra_inputs(a))]))
    venv.training = False
    res["PPO agent"] = run_ppo(PPO.load(out / "best_model"), venv, items, a.split, eps, **extra_inputs(a))
    table = pd.DataFrame({n: {"mean %/month": d.return_pct.mean(), "median %/month": d.return_pct.median(),
                              "worst": d.return_pct.min(), "% months > 0": (d.return_pct > 0).mean() * 100,
                              "trades/month": d.n_trades.mean()}
                          for n, d in res.items()}).T.round(1)
    table.index.name = "strategy"
    print(f"\n=== {item}: {a.split} set, {len(eps)} episodes ===\n{table.to_string()}\n", flush=True)
    table.to_csv(RESULTS / f"{item}_{a.split}.csv")


def run_item(item, a):
    if a.jobs > 1:
        torch.set_num_threads(1)                 # avoid the parallel runs fighting for the same cores
    items = load_all([item], real_flow=a.real_flow)
    if a.skip_trained and (MODELS / item / "last_model.zip").exists():
        print(f"{item}: already trained, evaluating only", flush=True)
    else:
        print(f"{item}: training", flush=True)
        t = time.time()
        train_item(item, items, a)
        print(f"{item}: trained in {(time.time()-t)/60:.0f} min", flush=True)
    evaluate_item(item, items, a)


def summarize(done, split):
    """One line per item: PPO against the best baseline of that item."""
    rows = []
    for item in done:
        mean = pd.read_csv(RESULTS / f"{item}_{split}.csv", index_col="strategy")["mean %/month"]
        base = mean.drop("PPO agent")
        ppo, best = mean["PPO agent"], base.max()
        rows.append({"item": item, "PPO %/month": ppo, "best baseline %/month": best, "best baseline": base.idxmax(),
                     "difference (points)": round(ppo - best, 1),
                     # a relative improvement is meaningless when the baseline loses money or earns nothing
                     "improvement %": round((ppo / best - 1) * 100, 1) if best > 0 else float("nan")})
    s = pd.DataFrame(rows).set_index("item")
    print(f"\n=== SUMMARY ({split} set) ===\n{s.to_string()}")
    print(f"\nPPO beats the best baseline on {(s['difference (points)'] > 0).sum()}/{len(s)} items")
    print(f"average over items: PPO {s['PPO %/month'].mean():.1f}%  best baseline {s['best baseline %/month'].mean():.1f}%")
    s.to_csv(RESULTS / f"summary_per_item_models_{split}.csv")
    ax = s[["PPO %/month", "best baseline %/month"]].plot.bar(figsize=(12, 5), width=0.8)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_ylabel("mean monthly return (%)"); ax.set_title(f"One model per item vs best baseline ({split})")
    ax.tick_params(axis="x", labelsize=7); ax.set_xlabel("")
    plt.tight_layout(); plt.savefig(RESULTS / f"summary_per_item_models_{split}.png", dpi=130)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(allow_abbrev=False)    # the folders depend on the exact option names
    ap.add_argument("--items", nargs="+", default=ITEMS, choices=ITEMS, metavar="ITEM")
    ap.add_argument("--steps", type=int, default=3_000_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--val-every", type=int, default=400_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--split", default="test", help="split used for the final comparison")
    ap.add_argument("--eval-episodes", type=int, default=20, help="months per item in the final comparison")
    ap.add_argument("--jobs", type=int, default=1, help="number of items trained in parallel")
    ap.add_argument("--skip-trained", action="store_true", help="do not retrain items that already finished")
    ap.add_argument("--election", action="store_true", help="give the agent the time before the next election")
    ap.add_argument("--spooky", action="store_true", help="give the agent the time before the next Spooky Festival")
    ap.add_argument("--real-flow", action="store_true", help="fill orders with the volume really traded in each step, and show the recent volume to the agent")
    ap.add_argument("--no-volume-inputs", action="store_true",
                    help="with --real-flow: do not add the recent volume to the inputs (previous behaviour)")
    ap.add_argument("--compact", action="store_true",
                    help="remove the redundant and least useful inputs (see COMPACT_DROP in bazaar_rl/data.py)")
    ap.add_argument("--minimal", action="store_true",
                    help="keep only the strongest inputs (see MINIMAL_KEEP in bazaar_rl/data.py)")
    a = ap.parse_args()
    if a.minimal and a.compact:
        ap.error("--minimal already includes --compact")
    RESULTS.mkdir(exist_ok=True)

    done = []
    if a.jobs > 1:
        with ProcessPoolExecutor(a.jobs) as pool:
            futures = {pool.submit(run_item, item, a): item for item in a.items}
            for f in as_completed(futures):
                try:
                    f.result()
                    done.append(futures[f])
                except Exception:                # one failing item must not lose the others
                    print(f"{futures[f]} FAILED"); traceback.print_exc()
    else:
        for item in a.items:
            try:
                run_item(item, a)
                done.append(item)
            except Exception:
                print(f"{item} FAILED"); traceback.print_exc()
    if done:
        summarize(sorted(done), a.split)
