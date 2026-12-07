"""SkyBlock election calendar, computed from the real date (no external data needed).

One SkyBlock year lasts 124 real hours (372 days of 20 minutes) and has one mayor election, whose vote
closes on Late Spring 27th: that is when the new mayor takes office.
"""
import numpy as np

EPOCH = 1560275700                      # start of SkyBlock year 1 (Unix time, UTC)
SB_DAY = 1200                           # one SkyBlock day = 20 minutes, in seconds
YEAR = 372 * SB_DAY                     # 12 months of 31 days
ELECTION_END = (2 * 31 + 26) * SB_DAY   # Late Spring 27th, counted from the start of the year
SPOOKY_START = (7 * 31 + 28) * SB_DAY   # Spooky Festival: starts on Autumn 29th
PERIOD_MIN = YEAR / 60                  # 7440 minutes between two elections (or two festivals)


def _minutes_until(ts, offset):
    """Minutes until the next occurrence of a calendar date, for an array of naive UTC datetime64."""
    seconds = ts.astype("datetime64[s]").astype(np.int64)
    return ((EPOCH + offset - seconds) % YEAR) / 60


def minutes_to_election(ts):
    """Minutes until the next end of vote."""
    return _minutes_until(ts, ELECTION_END)


def minutes_to_spooky(ts):
    """Minutes until the next start of the Spooky Festival."""
    return _minutes_until(ts, SPOOKY_START)
