# Reinforcement learning on the Hypixel SkyBlock Bazaar

A PPO agent that learns to trade items on the Bazaar (the in-game market of Hypixel SkyBlock) by placing
buy and sell orders in a simulated order book, and a comparison with a classic rule-based "flipper".

## Idea
- **Data**: 3 years of order-book snapshots (5-minute steps) for 10 items, from [SkyCofl](https://sky.coflnet.com/data).
- **Simulator** (`bazaar_rl/env.py`): the agent places orders at the top of the book, cancels them, or waits.
  Orders fill from the real traded volume (reconstructed from the weekly counters), with the 1.25 % tax.
- **Agent**: PPO (Stable-Baselines3) on about 20 inputs per item: spread, price versus its 7-day mean, order-book
  depth, own orders, time of day, time before the next mayor election, recent buy volume.
- **Evaluation**: chronological split (train, validation, test), the same random months for every strategy.
- **Baseline**: margin flipper, which flips an item when the net margin exceeds 2 %.

## Results (test period, average monthly return per item, 100M coins)
| strategy | return / month |
|---|---|
| margin flipper | 387 % |
| PPO + election timer | 618 % |
| PPO, 20 inputs only | 584 % |

These figures are far too high to be real profits: the simulator assumes half of the traded volume reaches the
agent's orders. Compare strategies with each other, not with real life.

A last model (`train_portfolio.py`) trades the 10 items together with one network and one shared capital.
It is still under work.

## Run
```bash
pip install -r requirements.txt
# 1. data (needs a SkyCofl Premium+ token in data/.env : SKYCOFL_TOKEN=...)
python3 data/getdata.py
python3 data/compute_demand.py
# 2. one PPO agent per item, and the comparison on the test period
python3 train.py --real-flow --election --minimal         # 20 inputs; see --help for the other variants
python3 compare.py --help
# 3. one agent for all items
python3 train_portfolio.py --per-item
```

## Files
- `bazaar_rl/`: data loading, election calendar, simulator, benchmark strategies, evaluation.
- `train.py`, `compare.py`, `diagnose.py`, `explain.py`, `visualize.py`: training, comparison, analysis, plots.
- `train_portfolio.py`, `bazaar_rl/portfolio_env.py`: the multi-item agent.

## AI usage
This project was created between 2023 and 2026 (and is still evolving when I'm learning new things). Between 2023 - 2024 it was written by hand, then slowly switched to chatbot generated part (30-50 ligne of code at a time) and then more recently using claude code.