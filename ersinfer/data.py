"""Load a real session from FastF1 into the frame the pipeline expects."""
import numpy as np
import pandas as pd


def load_session(year: int, event: str, session: str = "R", cache_dir: str = "f1cache"):
    import fastf1
    fastf1.Cache.enable_cache(cache_dir)
    s = fastf1.get_session(year, event, session)
    s.load(laps=True, telemetry=True, weather=True, messages=False)
    return s


def driver_frame(sess, drv: str) -> pd.DataFrame:
    """Raw car data for one driver (no resampling), with lap numbers and distance."""
    tel = sess.car_data[drv].add_distance()
    laps = sess.laps.pick_drivers(drv).sort_values("LapNumber")
    starts = laps["LapStartTime"].dt.total_seconds().to_numpy()
    nums = laps["LapNumber"].to_numpy()
    t = tel["SessionTime"].dt.total_seconds().to_numpy()
    idx = np.searchsorted(starts, t, side="right") - 1
    ok = idx >= 0
    df = pd.DataFrame({
        "Time": t[ok],
        "Speed": tel["Speed"].to_numpy()[ok],
        "Throttle": np.clip(tel["Throttle"].to_numpy()[ok], 0, 100),
        "Brake": tel["Brake"].to_numpy()[ok].astype(bool),
        "Distance": tel["Distance"].to_numpy()[ok],
        "LapNumber": nums[idx[ok]].astype(int),
    })
    pit = laps[laps["PitInTime"].notna() | laps["PitOutTime"].notna()]["LapNumber"].astype(int).tolist()
    df.attrs["pit_laps"] = pit
    return df


def air_density(sess) -> float:
    """Air density from session weather (ideal gas, dry air)."""
    try:
        w = sess.weather_data
        T = w["AirTemp"].median() + 273.15
        p = w["Pressure"].median() * 100.0
        return float(p / (287.05 * T))
    except Exception:
        return 1.18
