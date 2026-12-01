# ersinfer

Estimates every car's **battery state of charge (SoC)** in 2026 F1 races from public timing data (FastF1).
The broadcast stopped showing the SoC graphic mid-season. This puts an estimate back, with honest error bands.

## Run

```bash
pip install -e .
python -m ersinfer demo                                # synthetic car with known truth
python -m ersinfer run 2026 Australia R                # all drivers -> out/report.html (TracingInsights mirror, no login)
python -m ersinfer run 2026 Australia R --source fastf1 # FastF1 direct (needs F1TV sign-in since Oct 2026)
python -m ersinfer run 2026 Australia R --drivers 63,12 --labels labels.csv
pytest -q
```

Outputs: `out/report.html`, `laps_<drv>.csv` (deploy/harvest MJ, SoC p10/p50/p90 per lap), `clips_<drv>.csv`, `summary.json`.

## How it works

1. **dv/dt without resampling.** Local least-squares slope on raw ~4 Hz timestamps (FastF1 warns against integrating raw samples).
2. **Power + drag fit.** On flat-out straights: `a = P_j/(m v) - k v² - Crr g`. Shared drag `k`, separate power `P_j` per straight. This handles straights at full ERS and straights at ICE-only. The top power level is calibrated to ICE + full ERS, so mass and drag errors cancel.
3. **Clipping detection.** A power step-down in each straight is found by a change-point search.
4. **Clip classification.** *Clipping ≠ empty battery.* Cars cut deployment at the end of a straight on purpose. A clip is called **battery-limited** only when it comes ≥8 km/h earlier than that car's usual clip on that straight. Only battery-limited clips anchor the SoC near the floor.
5. **Harvest.** Braking (capped at the ERS power), super-clipping (power below ICE at full throttle), and part-throttle charging. Part-throttle charging cannot be seen in speed data, so it is solved per car from an energy closure: over laps 2+ the battery cycles, so harvest ≈ deploy.
6. **SoC filter.** A bounded integrator with a per-lap harvest cap. Monte Carlo over mass, regen efficiency, battery window, and start charge gives the p10–p90 band.

## Validation

- **Synthetic** (`demo`, `tests/`): a 100 Hz physics car is downsampled to jittery 4 Hz with integer km/h speed. The mean lap-end error is about 9–12 SoC points in steady and draining scenarios. The power fit is within about 10%.
- **Real:** build `labels.csv` (`driver,lap,soc_pct`) by reading the broadcast SoC graphic at lap end from the early 2026 races, which showed it. Publish only the numbers, never the footage. Run with `--labels`.
- **Kill rule:** if the real MAE is above 20 points, ship only the clipping detector.

## Known limits (read before posting anything)

- Constants marked `UNVERIFIED` in `config.py` (mass, battery window, regen efficiency) must be checked against FIA 2026 Technical Regulations Section C.
- Active aero changes drag on the straights. The model assumes one straight-mode drag level per car.
- The race-start SoC is unknown (assumed 70–100%).
- Safety car / VSC / red-flag laps and pit laps are masked (no energy counted); after an SC/VSC period the battery is assumed recharged to 70–100%. Restart laps can still trigger false low-battery anchors.
- **Bands are too narrow:** on synthetic data only ~25% of true values fall inside p10–p90. The bands cover parameter uncertainty, not model error. Widen them, or calibrate them on real labels, before calling them confidence intervals.
- Synthetic validation is easier than reality. Treat real numbers as estimates until labels confirm them.

## Prior art

- Kleisarchaki 2026, "Opponent State Inference Under Partial Observability" (arXiv:2603.01290): a discrete HMM over rival charge. Code not yet released. This tool is physics-based and open, and the two are complementary.
