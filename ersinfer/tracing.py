"""Loader for the TracingInsights public telemetry mirror (no F1TV login needed).

F1 put its data API behind F1TV sign-in in October 2026, so plain FastF1 now
needs an account. TracingInsights publishes per-lap telemetry per session on
GitHub: <Event>/<Session>/<DRV>/<lap>_tel.json with keys time, speed,
throttle, brake, distance (per-lap relative).
"""
import json
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

RAW = "https://raw.githubusercontent.com/TracingInsights/{year}/main/{path}"

SESSIONS = {"R": "Race", "Q": "Qualifying", "S": "Sprint", "FP1": "Practice 1",
            "FP2": "Practice 2", "FP3": "Practice 3"}


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "ersinfer"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _q(*parts):
    return "/".join(urllib.parse.quote(p) for p in parts)


def list_drivers(year: int, event: str, session: str = "R"):
    d = _get(RAW.format(year=year, path=_q(event, SESSIONS.get(session, session), "drivers.json")))
    return sorted(x["driver"] for x in d["drivers"])


def _laptimes(year, event, session, drv):
    return _get(RAW.format(year=year, path=_q(event, SESSIONS.get(session, session), drv, "laptimes.json")))


def lap_flags(year, event, drv, session="R"):
    """Per-lap flags from laptimes.json.

    neutral: safety car / VSC / red flag (track status codes 4,5,6,7) -> the
             car is not racing, energy use is unrepresentative, and the battery
             is usually topped up afterwards.
    pit:     in-lap or out-lap (pit lane speed limit distorts the physics).
    """
    lt = _laptimes(year, event, session, drv)
    flags = {}
    for i, lap in enumerate(lt["lap"]):
        st = str(lt["status"][i])
        neutral = any(c in st for c in "4567")
        pit = lt["pin"][i] not in (None, "None") or lt["pout"][i] not in (None, "None")
        flags[int(lap)] = (neutral, pit)
    return flags


def driver_frame(year: int, event: str, drv: str, session: str = "R", workers: int = 16) -> pd.DataFrame:
    """Concatenate per-lap telemetry into one continuous frame for the pipeline."""
    sess = SESSIONS.get(session, session)
    flags = lap_flags(year, event, drv, session)
    laps = sorted(flags)

    def fetch(lap):
        try:
            return lap, _get(RAW.format(year=year, path=_q(event, sess, drv, f"{lap}_tel.json")))["tel"]
        except Exception:
            return lap, None

    with ThreadPoolExecutor(workers) as ex:
        got = dict(ex.map(fetch, laps))

    parts, t_off, d_off = [], 0.0, 0.0
    for lap in laps:
        tel = got.get(lap)
        if not tel or not tel.get("time"):
            t_off += 5.0  # unknown lap: leave a gap (gaps > 1 s add no energy)
            continue
        t = np.asarray(tel["time"], float)
        d = np.asarray(tel["distance"], float)
        parts.append(pd.DataFrame({
            "Time": t + t_off,
            "Speed": np.asarray(tel["speed"], float),
            "Throttle": np.clip(np.asarray(tel["throttle"], float), 0, 100),
            "Brake": np.asarray(tel["brake"]).astype(bool),
            "Distance": d + d_off,
            "LapNumber": lap,
            "Neutral": flags.get(lap, (False, False))[0],
            "Pit": flags.get(lap, (False, False))[1],
        }))
        t_off += t[-1] + 0.05
        d_off += d[-1]
    if not parts:
        raise RuntimeError(f"no telemetry for {drv}")
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates("Time").reset_index(drop=True)


def air_density(year, event, session="R"):
    try:
        w = _get(RAW.format(year=year, path=_q(event, SESSIONS.get(session, session), "weather.json")))
        T = np.median(w["wAT"]) + 273.15
        p = np.median(w["wP"]) * 100.0
        return float(p / (287.05 * T))
    except Exception:
        return 1.18
