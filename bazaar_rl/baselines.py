"""Rule-based trading strategies used as benchmarks. Each takes the env and returns an action."""
from .env import A_WAIT, A_BUY_TOP, A_SELL_TOP, A_INSTA_SELL, A_CANCEL_BUY, A_CANCEL_SELL
from .data import TAX


def hold(env):
    return A_WAIT


class Flipper:
    """Classic Bazaar flipping: bid at the top, sell at the top, repeat.

    min_margin : only start a flip if the net margin of a top-of-book flip (tax on buy AND sell) exceeds it
    stop_loss  : instant-sell the inventory if its after-sale-tax value drops this far below its
                 cost, buy tax included (so the round-trip tax counts toward the threshold)
    """

    def __init__(self, min_margin=-1.0, stop_loss=None):
        self.min_margin, self.stop_loss = min_margin, stop_loss

    def __call__(self, env):
        have = env.inv_total >= 1
        if have:
            if self.stop_loss is not None:
                value = env.data.bid[env.t] * (1 - TAX)       # what a sale would net per unit
                if value < env.avg_cost * (1 - self.stop_loss):  # avg_cost already includes the buy tax
                    return A_CANCEL_SELL if env.sell_rem >= 1 else A_INSTA_SELL
            return A_SELL_TOP  # (re)post at top; no-op if already top
        if env.buy_rem >= 1:
            return A_BUY_TOP if env.net_margin() > self.min_margin else A_CANCEL_BUY
        return A_BUY_TOP if env.net_margin() > self.min_margin else A_WAIT


def make_strategies():
    return {
        "hold (do nothing)": hold,
        "naive flipper": Flipper(),
        "margin flipper (>2%)": Flipper(min_margin=0.02),
        "margin flipper (>2%) + stop-loss 5%": Flipper(min_margin=0.02, stop_loss=0.05),
    }
