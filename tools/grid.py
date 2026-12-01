"""Run a whole session in resumable batches (each driver saved separately).

  python tools/grid.py run 2026 "Australian Grand Prix" R RUS VER ...   # or 'all'
  python tools/grid.py report 2026 "Australian Grand Prix" R
"""
import os
import pickle
import sys
from concurrent.futures import ProcessPoolExecutor

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ersinfer import Config, run_driver, report, tracing  # noqa: E402

MC = int(os.environ.get("ERS_MC", "40"))


def _dir(year, event, session):
    d = os.path.join("runs", f"{year}_{event.replace(' ', '_')}_{session}")
    os.makedirs(d, exist_ok=True)
    return d


def one(args):
    year, event, session, drv, rho = args
    out = os.path.join(_dir(year, event, session), f"{drv}.pkl")
    if os.path.exists(out):
        return drv, "cached"
    cfg = Config()
    cfg.car.rho = rho
    cfg.detect.mc_samples = MC
    try:
        res = run_driver(tracing.driver_frame(year, event, drv, session), cfg)
    except Exception as e:
        return drv, f"skipped ({e})"
    with open(out, "wb") as f:
        pickle.dump(res, f)
    return drv, "ok"


def main():
    cmd, year, event, session = sys.argv[1], int(sys.argv[2]), sys.argv[3], sys.argv[4]
    if cmd == "run":
        drivers = sys.argv[5:]
        if drivers == ["all"]:
            drivers = tracing.list_drivers(year, event, session)
        rho = tracing.air_density(year, event, session)
        jobs = [(year, event, session, d, rho) for d in drivers]
        with ProcessPoolExecutor(int(os.environ.get("ERS_WORKERS", "2"))) as ex:
            for drv, status in ex.map(one, jobs):
                print(drv, status, flush=True)
    else:
        d = _dir(year, event, session)
        results = {}
        for fn in sorted(os.listdir(d)):
            if fn.endswith(".pkl"):
                with open(os.path.join(d, fn), "rb") as f:
                    results[fn[:-4]] = pickle.load(f)
        print(report.write(os.path.join(d, "report"),
                           f"{year} {event} {session}: estimated battery state (unvalidated)", results,
                           notes="SC/VSC and pit laps are frozen; battery assumed recharged after SC/VSC."))


if __name__ == "__main__":
    main()
