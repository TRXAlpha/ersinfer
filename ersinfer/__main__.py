"""CLI.

  python -m ersinfer demo                         # synthetic car, known truth
  python -m ersinfer run 2026 Australia R         # real race via FastF1
  python -m ersinfer run 2026 Australia R --drivers 63,12 --labels labels.csv
"""
import argparse

import numpy as np
import pandas as pd

from .config import Config
from .infer import run_driver
from . import report


def validate(results, labels: pd.DataFrame):
    """labels.csv: driver,lap,soc_pct  (read off the broadcast graphic at lap end)."""
    errs, inband = [], []
    for drv, res in results.items():
        L = labels[labels["driver"].astype(str) == str(drv)].merge(res["laps"], on="lap")
        errs += list((L["soc_pct"] - L["soc_end_p50"]).abs())
        inband += list((L["soc_pct"] >= L["soc_end_p10"]) & (L["soc_pct"] <= L["soc_end_p90"]))
    if not errs:
        return "no overlapping labels"
    mae = float(np.mean(errs))
    verdict = "PASS" if mae <= 20 else "FAIL (ship clipping detector only)"
    return f"labels={len(errs)} MAE={mae:.1f} pts  in-band={np.mean(inband):.0%}  -> {verdict}"


def main():
    ap = argparse.ArgumentParser(prog="ersinfer")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", default="out_demo")
    r = sub.add_parser("run")
    r.add_argument("year", type=int); r.add_argument("event"); r.add_argument("session", nargs="?", default="R")
    r.add_argument("--drivers", default=""); r.add_argument("--labels", default="")
    r.add_argument("--out", default="out"); r.add_argument("--mc", type=int, default=200)
    r.add_argument("--source", choices=["tracing", "fastf1"], default="tracing",
                   help="tracing = TracingInsights GitHub mirror (no login); fastf1 needs F1TV sign-in")
    a = ap.parse_args()
    cfg = Config()

    if a.cmd == "demo":
        from .synth import simulate
        results, truth = {}, []
        for name, kw in {"steady": {}, "draining": {"corner_harvest": 40e3, "superclip": 60e3}}.items():
            df = simulate(laps=10, **kw)
            cfg.detect.mc_samples = 60
            results[name] = run_driver(df, cfg)
            t = df.groupby("LapNumber")["soc_true"].last().reset_index()
            truth.append(t.rename(columns={"LapNumber": "lap", "soc_true": "soc_pct"}).assign(driver=name))
        labels = pd.concat(truth)
        print(validate(results, labels))
        print(report.write(a.out, "ersinfer demo (synthetic, black dots = truth)", results, labels))
        return

    cfg.detect.mc_samples = a.mc
    results = {}
    if a.source == "tracing":
        from . import tracing
        event = a.event if a.event.endswith("Grand Prix") else f"{a.event} Grand Prix"
        cfg.car.rho = tracing.air_density(a.year, event, a.session)
        drivers = a.drivers.split(",") if a.drivers else tracing.list_drivers(a.year, event, a.session)
        load = lambda d: tracing.driver_frame(a.year, event, d, a.session)
    else:
        from .data import load_session, driver_frame, air_density
        sess = load_session(a.year, a.event, a.session)
        cfg.car.rho = air_density(sess)
        drivers = a.drivers.split(",") if a.drivers else list(sess.drivers)
        load = lambda d: driver_frame(sess, d)
    for drv in drivers:
        try:
            results[drv] = run_driver(load(drv), cfg)
            print(f"{drv}: ok", flush=True)
        except Exception as e:  # one bad trace must not kill the race
            print(f"{drv}: skipped ({e})", flush=True)
    labels = pd.read_csv(a.labels) if a.labels else None
    if labels is not None:
        print(validate(results, labels))
    print(report.write(a.out, f"{a.year} {a.event} {a.session}: estimated battery state", results, labels,
                       notes=f"Air density {cfg.car.rho:.3f} kg/m³."))


if __name__ == "__main__":
    main()
