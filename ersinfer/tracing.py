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
API = "https://api.github.com/repos/TracingInsights/{year}/contents/{path}"

SESSIONS = {"R": "Race", "Q": "Qualifying", "S": "Sprint", "FP1": "Practice 1",
            "FP2": "Practice 2", "FP3": "Practice 3"}


def _get(url, timeout=30):
    req = urllib.request.Request(url, headers={"User-Agent": "ersinfer"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.load(r)


def _q(*parts):
    return "/".join(urllib.parse.quote(p) for p in parts)


def list_drivers(year: int, event: str, session: str = "R"):
    items = _get(API.format(year=year, path=_q(event, SESSIONS.get(session, session))))
    return sorted(x["name"] for x in items if x["type"] == "dir")


def list_laps(year, event, session, drv):
    items = _get(API.format(year=year, path=_q(event, SESSIONS.get(session, session), drv)))
    laps = [int(x["name"].split("_")[0]) for x in items if x["name"].endswith("_tel.json")]
    return sorted(laps)


def driver_frame(year: int, event: str, drv: str, session: str = "R", workers: int = 16) -> pd.DataFrame:
    """Concatenate per-lap telemetry into one continuous frame for the pipeline."""
    sess = SESSIONS.get(session, session)
    laps = list_laps(year, event, session, drv)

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
