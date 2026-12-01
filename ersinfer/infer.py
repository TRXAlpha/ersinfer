"""Per-car energy inference: clipping, deploy, harvest, state-of-charge band."""
from dataclasses import dataclass, replace

import numpy as np
import pandas as pd

from .config import Config, CarParams
from .physics import local_slope, fit_multi_level, power_trace
from .segments import straights, braking_zones


@dataclass
class ClipEvent:
    lap: int
    t_start: float
    distance_m: float
    duration_s: float
    drop_w: float
    speed_kmh: float
    straight_id: int = -1
    battery_limited: bool = False


def _change_point(p: np.ndarray, t: np.ndarray, min_after_s: float):
    """Best single step-down in power. Returns (idx, drop_w) or (None, 0)."""
    best, best_drop = None, 0.0
    for i in range(3, len(p) - 1):
        if t[-1] - t[i] < min_after_s:
            break
        before, after = np.nanmedian(p[:i]), np.nanmedian(p[i:])
        drop = before - after
        if drop > best_drop:
            best, best_drop = i, drop
    return best, best_drop


def _classify_clips(clips, df, early_kmh):
    """A clip is 'battery limited' only if it comes clearly earlier (lower speed)
    than this car's usual clip on the same straight. Normal end-of-straight
    clipping is a strategy choice and says nothing about an empty battery."""
    if not clips:
        return
    lap_len = df.groupby("LapNumber")["Distance"].agg(lambda x: x.max() - x.min()).median()
    lap_start = df.groupby("LapNumber")["Distance"].min()
    for c in clips:
        pos = c.distance_m - lap_start.get(c.lap, 0.0)
        c.straight_id = int(pos // 250)  # 250 m buckets identify the straight
    by = {}
    for c in clips:
        by.setdefault(c.straight_id, []).append(c.speed_kmh)
    for c in clips:
        speeds = by[c.straight_id]
        if len(speeds) >= 3 and c.speed_kmh < np.median(speeds) - early_kmh:
            c.battery_limited = True


def prepare(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """df columns: Time(s float or timedelta), Speed(km/h), Throttle, Brake, Distance, LapNumber."""
    df = df.copy()
    t = df["Time"]
    df["t"] = t.dt.total_seconds() if hasattr(t, "dt") else t.astype(float)
    df = df.sort_values("t").reset_index(drop=True)
    df["v"] = df["Speed"].astype(float) / 3.6
    df["a"] = local_slope(df["t"].to_numpy(), df["v"].to_numpy(), cfg.detect.accel_window_s)
    return df


def fit_car(df: pd.DataFrame, cfg: Config, iters: int = 3):
    """Fit flat-out power and drag. Skip the first second of each straight
    (accel estimate is polluted by the corner exit), then iterate: find the
    power step-down in each straight and refit on pre-clip samples only."""
    c, d = cfg.car, cfg.detect
    v_all, a_all, t_all = df["v"].to_numpy(), df["a"].to_numpy(), df["t"].to_numpy()
    segs = []
    for s, e in straights(df, d.full_throttle, d.min_straight_s):
        s2 = s + int(np.searchsorted(t_all[s:e], t_all[s] + 1.0))
        if e - s2 >= 6:
            segs.append([s2, e])
    if not segs:
        return np.nan, np.nan
    ends = [e for _, e in segs]
    p_high = k = np.nan
    for _ in range(iters):
        groups = [(v_all[s:e2], a_all[s:e2]) for (s, _), e2 in zip(segs, ends)]
        pj, k = fit_multi_level(groups, c.mass_kg, c.crr, c.g)
        pj = pj[np.isfinite(pj)]
        if not len(pj) or not np.isfinite(k):
            break
        p_high = float(np.percentile(pj, 90))  # full-deploy straights set the ceiling
        p = power_trace(v_all, a_all, c.mass_kg, k, c.crr, c.g)
        for j, (s, e) in enumerate(segs):
            cp, drop = _change_point(p[s:e], t_all[s:e], d.min_clip_s)
            ends[j] = s + cp if (cp is not None and drop >= d.clip_drop_w and cp >= 4) else e
    return p_high, k


def analyse(df: pd.DataFrame, cfg: Config, p_high=None, k=None):
    """One deterministic pass. Returns (per-sample frame, clip events, fit)."""
    c, d = cfg.car, cfg.detect
    if p_high is None:
        p_high, k = fit_car(df, cfg)
    # Scale-calibrate: the fitted flat-out power is assumed to be ICE + full ERS.
    # This cancels errors in assumed mass/drag; only power *ratios* matter.
    scale = (c.p_ice_w + c.p_ers_max_w) / p_high
    v, a, t = df["v"].to_numpy(), df["a"].to_numpy(), df["t"].to_numpy()
    p = power_trace(v, a, c.mass_kg, k, c.crr, c.g) * scale

    dt = np.clip(np.diff(t, prepend=t[0]), 0, 1.0)  # data gaps must not create energy
    n = len(df)
    sc = df["Neutral"].to_numpy().astype(bool) if "Neutral" in df else np.zeros(n, bool)
    pit = df["Pit"].to_numpy().astype(bool) if "Pit" in df else np.zeros(n, bool)
    masked = sc | pit  # SC/VSC/red and pit laps: physics not representative
    deploy = np.zeros(len(df))
    harvest = np.zeros(len(df))
    clip_flag = np.zeros(len(df), dtype=bool)
    clips = []

    for s, e in straights(df, d.full_throttle, d.min_straight_s):
        if masked[s:e].mean() > 0.5:
            continue
        ps, ts = p[s:e] / scale, t[s:e]
        idx, drop = _change_point(ps, ts, d.min_clip_s)
        if idx is not None and drop >= d.clip_drop_w:
            i0 = s + idx
            clip_flag[i0:e] = True
            clips.append(ClipEvent(int(df["LapNumber"].iat[i0]), float(t[i0]),
                                   float(df["Distance"].iat[i0]), float(t[e - 1] - t[i0]), float(drop),
                                   float(v[i0] * 3.6)))
        seg = np.clip(ps * scale - c.p_ice_w, -c.p_ers_max_w, c.p_ers_max_w)
        deploy[s:e] = np.clip(seg, 0, None)
        harvest[s:e] = np.clip(-seg, 0, None) * c.regen_eff  # super-clipping harvest

    _classify_clips(clips, df, d.early_clip_kmh)

    for s, e in braking_zones(df):
        brake_p = -(p[s:e])  # power removed beyond drag+rolling
        harvest[s:e] += np.clip(brake_p, 0, c.p_ers_max_w) * c.regen_eff

    # Part-throttle harvest (ICE charging the battery off-throttle) is invisible in
    # speed data. Close the energy budget instead: over a race the battery cycles,
    # so total harvest ~= total deploy. Solve for the missing constant rate.
    part = (df["Throttle"].to_numpy() < d.full_throttle) & ~df["Brake"].to_numpy().astype(bool)
    laps_arr = df["LapNumber"].to_numpy()
    steady = (laps_arr > laps_arr.min()) & ~masked  # lap 1 and masked laps excluded
    t_part = (dt * part * steady).sum()
    gap = (deploy * dt * steady).sum() - (harvest * dt * steady).sum()
    if d.closure and t_part > 0 and df["LapNumber"].nunique() >= 3:
        rate = float(np.clip(gap / (c.regen_eff * t_part), 0, c.p_ers_max_w))
    else:
        rate = c.part_throttle_harvest_w
    harvest[part] += rate * c.regen_eff
    deploy[masked] = 0.0
    harvest[masked] = 0.0

    out = pd.DataFrame({
        "t": t, "lap": df["LapNumber"].to_numpy(), "distance": df["Distance"].to_numpy(),
        "deploy_j": deploy * dt, "harvest_j": harvest * dt, "clip": clip_flag,
        "neutral": sc, "pit": pit,
    })
    return out, clips, (p_high, k, rate)


def soc_track(frame: pd.DataFrame, clips, car: CarParams, start_frac=1.0, floor_frac=0.08,
              recharge_frac=None):
    """Bounded integrator with per-lap harvest cap.

    - Battery-limited clip onset anchors SoC toward the floor.
    - Masked samples (SC/VSC/pit) add no energy; after a safety-car or VSC
      period the battery is assumed topped up to recharge_frac (cars harvest
      freely behind the safety car).
    """
    cap = car.soc_cap_j
    soc = cap * start_frac
    recharge = cap * (start_frac if recharge_frac is None else recharge_frac)
    clip_ts = {round(ce.t_start, 3) for ce in clips if ce.battery_limited}
    lap_harv = {}
    res = np.empty(len(frame))
    neutral = frame["neutral"].to_numpy() if "neutral" in frame else np.zeros(len(frame), bool)
    prev_neutral = False
    for i, (lap, dep, harv, t) in enumerate(zip(frame["lap"], frame["deploy_j"], frame["harvest_j"], frame["t"])):
        if prev_neutral and not neutral[i]:
            soc = max(soc, recharge)
        prev_neutral = bool(neutral[i])
        used = lap_harv.get(lap, 0.0)
        harv = min(harv, max(0.0, car.harvest_cap_j - used))
        lap_harv[lap] = used + harv
        soc = min(cap, max(0.0, soc - dep + harv))
        if round(t, 3) in clip_ts:  # observation: early clip => battery near floor
            soc = min(soc, floor_frac * cap) * 0.5 + floor_frac * cap * 0.5
        res[i] = soc
    return res


def run_driver(df: pd.DataFrame, cfg: Config, seed=0):
    """Full pipeline with Monte Carlo over the uncertain parameters."""
    df = prepare(df, cfg)
    base, clips, fit = analyse(df, cfg)
    rng = np.random.default_rng(seed)
    socs = []
    # Physics runs once. Mass and drag errors cancel through the power
    # calibration, so the Monte Carlo varies only what does not cancel:
    # harvest efficiency, battery window, start charge and post-SC recharge.
    for _ in range(cfg.detect.mc_samples):
        car = replace(cfg.car, soc_cap_j=cfg.car.soc_cap_j * rng.uniform(0.8, 1.2))
        fr = base.copy()
        fr["harvest_j"] = fr["harvest_j"] * rng.normal(1.0, 0.05)
        fr["deploy_j"] = fr["deploy_j"] * rng.normal(1.0, 0.03)
        socs.append(soc_track(fr, clips, car, start_frac=rng.uniform(0.7, 1.0),
                              recharge_frac=rng.uniform(0.7, 1.0)) / car.soc_cap_j * 100)
    socs = np.array(socs)
    base["soc_p10"], base["soc_p50"], base["soc_p90"] = np.percentile(socs, [10, 50, 90], axis=0)
    laps = base.groupby("lap").agg(
        deploy_mj=("deploy_j", lambda x: x.sum() / 1e6),
        harvest_mj=("harvest_j", lambda x: x.sum() / 1e6),
        soc_end_p10=("soc_p10", "last"), soc_end_p50=("soc_p50", "last"), soc_end_p90=("soc_p90", "last"),
        clip_s=("clip", "sum"),
        neutral=("neutral", "max"), pit=("pit", "max"),
    ).reset_index()
    return {"trace": base, "laps": laps, "clips": clips,
            "fit": {"p_total_kw": fit[0] / 1e3, "k": fit[1], "part_throttle_harvest_kw": fit[2] / 1e3}}
