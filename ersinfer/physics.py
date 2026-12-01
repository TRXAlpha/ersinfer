"""Longitudinal power estimation from sparse, jittery 4 Hz speed traces.

FastF1 data is ~4 Hz with irregular timestamps. We never integrate raw samples.
We estimate dv/dt with a local linear fit on the raw timestamps, then work
segment by segment.
"""
import numpy as np


def local_slope(t: np.ndarray, y: np.ndarray, window_s: float) -> np.ndarray:
    """dy/dt by least squares over +-window/2, on raw (non-resampled) timestamps."""
    out = np.full_like(y, np.nan, dtype=float)
    half = window_s / 2
    lo = 0
    hi = 0
    n = len(t)
    for i in range(n):
        while t[lo] < t[i] - half:
            lo += 1
        while hi < n and t[hi] <= t[i] + half:
            hi += 1
        tt, yy = t[lo:hi], y[lo:hi]
        if len(tt) >= 3:
            tc = tt - tt.mean()
            den = (tc * tc).sum()
            if den > 0:
                out[i] = (tc * (yy - yy.mean())).sum() / den
    return out


def fit_straight_model(v: np.ndarray, a: np.ndarray, mass: float, crr: float, g: float):
    """Fit a = P/(m v) - k v^2 - crr g on flat-out, unclipped samples.

    Returns (P_total_w, k) where k = 0.5 rho CdA / m. The 1/v and v^2 terms have
    different shapes, so P and drag are separable if speeds span a wide range.
    """
    ok = np.isfinite(a) & (v > 30)
    v, a = v[ok], a[ok]
    if len(v) < 10:
        return np.nan, np.nan
    X = np.column_stack([1.0 / (mass * v), -v * v])
    y = a + crr * g
    # robust: two passes, drop worst 15% residuals
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = np.abs(y - X @ coef)
    keep = res <= np.quantile(res, 0.85)
    coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    return float(coef[0]), float(coef[1])


def power_trace(v, a, mass, k, crr, g):
    """Instantaneous wheel power needed: m v (a + k v^2 + crr g)."""
    return mass * v * (a + k * v * v + crr * g)


def fit_multi_level(groups, mass: float, crr: float, g: float):
    """Shared drag k, separate power P_j per straight.

    groups: list of (v, a) arrays, one per straight (pre-clip samples).
    Handles races where some straights run at full ERS and others at ICE only.
    Returns (P_j array, k).
    """
    rows_v, rows_a, gid = [], [], []
    for j, (v, a) in enumerate(groups):
        ok = np.isfinite(a) & (v > 30)
        rows_v.append(v[ok]); rows_a.append(a[ok]); gid.append(np.full(ok.sum(), j))
    v, a, gid = np.concatenate(rows_v), np.concatenate(rows_a), np.concatenate(gid)
    n = len(groups)
    if len(v) < n + 10:
        return np.full(n, np.nan), np.nan
    X = np.zeros((len(v), n + 1))
    X[np.arange(len(v)), gid] = 1.0 / (mass * v)
    X[:, n] = -v * v
    y = a + crr * g
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = np.abs(y - X @ coef)
    keep = res <= np.quantile(res, 0.85)
    coef, *_ = np.linalg.lstsq(X[keep], y[keep], rcond=None)
    return coef[:n], float(coef[n])
