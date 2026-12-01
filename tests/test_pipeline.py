import numpy as np

from ersinfer.config import Config
from ersinfer.infer import run_driver
from ersinfer.physics import local_slope
from ersinfer.synth import simulate


def _cfg():
    c = Config()
    c.detect.mc_samples = 25
    return c


def test_local_slope_linear():
    t = np.cumsum(np.random.default_rng(0).uniform(0.2, 0.3, 200))
    assert np.nanmax(np.abs(local_slope(t, 3 * t + 1, 1.2) - 3)) < 1e-9


def test_power_fit_close_to_truth():
    r = run_driver(simulate(laps=5), _cfg())
    assert abs(r["fit"]["p_total_kw"] - 750) < 120


def test_steady_race_soc_error():
    df = simulate(laps=8)
    r = run_driver(df, _cfg())
    end = df.groupby("LapNumber")["soc_true"].last().to_numpy()
    assert np.mean(np.abs(r["laps"]["soc_end_p50"].to_numpy() - end)) < 20


def test_draining_race_soc_error():
    df = simulate(laps=8, corner_harvest=40e3, superclip=60e3)
    r = run_driver(df, _cfg())
    end = df.groupby("LapNumber")["soc_true"].last().to_numpy()
    assert np.mean(np.abs(r["laps"]["soc_end_p50"].to_numpy() - end)) < 20


def test_strategic_clipping_not_flagged_as_empty():
    r = run_driver(simulate(laps=8), _cfg())
    assert len(r["clips"]) > 0
    assert sum(c.battery_limited for c in r["clips"]) <= len(r["clips"]) * 0.1
