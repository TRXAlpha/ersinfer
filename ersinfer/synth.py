"""Synthetic 2026-style car on a toy track, with known true state of charge.

Used to test the pipeline because public SoC ground truth barely exists.
Output mimics FastF1: ~4 Hz jittery timestamps, integer km/h speed, bool brake.
"""
import numpy as np
import pandas as pd

TRACK = [  # (straight length m, corner speed km/h, corner length m)
    (900, 90, 120), (450, 160, 200), (1100, 70, 90), (300, 200, 250), (700, 120, 150),
]


def simulate(laps=8, p_ice=400e3, p_ers=350e3, mass=800, cda=1.0, rho=1.18, crr=0.012,
             soc_cap=4.0e6, reserve=0.12, regen_eff=0.85, harvest_cap=8.5e6,
             decel=38.0, corner_harvest=120e3, deploy_off_kmh=295, superclip=150e3,
             hz=100, seed=1):
    rng = np.random.default_rng(seed)
    k = 0.5 * rho * cda / mass
    dt = 1 / hz
    soc = soc_cap
    t = dist = 0.0
    v = TRACK[-1][1] / 3.6
    rows = []
    for lap in range(1, laps + 1):
        lap_harv = 0.0
        for L, vc_kmh, cl in TRACK:
            vc = vc_kmh / 3.6
            x = 0.0
            cut = False  # once deployment is cut on a straight it stays cut (no chatter)
            while x < L:  # straight: accelerate, then brake for the corner
                brake_d = max(0.0, (v * v - vc * vc) / (2 * decel))
                e = 0.0
                if L - x <= brake_d and v > vc:
                    a = -decel
                    p_brake = mass * v * (decel - k * v * v - crr * 9.81)
                    h = min(p_ers, max(0.0, p_brake)) * regen_eff * dt
                    h = min(h, harvest_cap - lap_harv)
                    lap_harv += h
                    soc = min(soc_cap, soc + h)
                    thr, brk = 0, True
                else:
                    if not cut and soc > reserve * soc_cap and v * 3.6 < deploy_off_kmh:
                        e = p_ers                        # full deploy
                    elif lap_harv < harvest_cap:
                        cut = True
                        e = -superclip                   # super-clipping: ICE charges battery
                    else:
                        cut = True
                        e = 0.0
                    P = p_ice + e
                    a = P / (mass * max(v, 5)) - k * v * v - crr * 9.81
                    if e > 0:
                        soc = max(0.0, soc - e * dt)
                    else:
                        h = min(-e * regen_eff * dt, harvest_cap - lap_harv)
                        lap_harv += h
                        soc = min(soc_cap, soc + h)
                    thr, brk = 100, False
                v = max(vc if brk else 1.0, v + a * dt)
                x += v * dt
                dist += v * dt
                t += dt
                rows.append((t, v, thr, brk, dist, lap, soc / soc_cap * 100, (e if not brk else 0.0)))
            v = vc
            for _ in range(int(cl / max(vc, 1) * hz)):  # corner, part throttle, ICE harvests
                h = min(corner_harvest * regen_eff * dt, harvest_cap - lap_harv)
                lap_harv += h
                soc = min(soc_cap, soc + h)
                dist += v * dt
                t += dt
                rows.append((t, v, 40, False, dist, lap, soc / soc_cap * 100, -corner_harvest))
    full = pd.DataFrame(rows, columns=["Time", "v", "Throttle", "Brake", "Distance", "LapNumber", "soc_true", "ers_true_w"])
    # downsample to jittery ~4 Hz like the public feed
    ts, keep, nxt = full["Time"].to_numpy(), [], 0.0
    for i, tt in enumerate(ts):
        if tt >= nxt:
            keep.append(i)
            nxt = tt + rng.uniform(0.2, 0.3)
    out = full.iloc[keep].reset_index(drop=True)
    out["Speed"] = np.round(out["v"] * 3.6 + rng.normal(0, 0.6, len(out)))
    return out.drop(columns="v")
