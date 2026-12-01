"""Exercise data.driver_frame against real FastF1 classes (no network)."""
import numpy as np
import pandas as pd
from fastf1.core import Telemetry

from ersinfer.data import driver_frame
from ersinfer.synth import simulate


class _Laps(pd.DataFrame):
    def pick_drivers(self, drv):
        return self[self["Driver"] == drv]


class _Sess:
    def __init__(self, df):
        tel = Telemetry({"SessionTime": pd.to_timedelta(df["Time"] + 1000, unit="s"),
                         "Time": pd.to_timedelta(df["Time"], unit="s"),
                         "Speed": df["Speed"], "Throttle": df["Throttle"], "Brake": df["Brake"]})
        self.car_data = {"1": tel}
        g = df.groupby("LapNumber")["Time"].min()
        self.laps = _Laps({"Driver": "1", "LapNumber": g.index.astype(float),
                           "LapStartTime": pd.to_timedelta(g.values + 1000, unit="s"),
                           "PitInTime": pd.NaT, "PitOutTime": pd.NaT})


def test_driver_frame_shapes():
    df = simulate(laps=3)
    out = driver_frame(_Sess(df), "1")
    assert {"Time", "Speed", "Throttle", "Brake", "Distance", "LapNumber"} <= set(out.columns)
    assert sorted(out["LapNumber"].unique()) == [1, 2, 3]
    assert out["Distance"].is_monotonic_increasing
