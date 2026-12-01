"""Split a lap trace into flat-out straights and braking zones."""
import numpy as np
import pandas as pd


def _runs(mask: np.ndarray):
    """Yield (start, end_exclusive) index pairs of True runs."""
    if not len(mask):
        return
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0]
    yield from zip(starts, ends)


def straights(df: pd.DataFrame, full_throttle: float, min_s: float):
    """Flat-out, no-brake runs at least min_s long. df needs t, Throttle, Brake."""
    t = df["t"].to_numpy()
    mask = (df["Throttle"].to_numpy() >= full_throttle) & ~df["Brake"].to_numpy().astype(bool)
    for s, e in _runs(mask):
        if e - s >= 4 and t[e - 1] - t[s] >= min_s:
            yield s, e


def braking_zones(df: pd.DataFrame):
    mask = df["Brake"].to_numpy().astype(bool)
    for s, e in _runs(mask):
        if e - s >= 2:
            yield s, e
