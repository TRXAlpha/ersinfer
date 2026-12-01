"""Physical constants and assumptions.

Every value marked UNVERIFIED must be checked against FIA 2026 F1 Technical
Regulations (Section C) before you publish numbers. They are parameters, not facts.
"""
from dataclasses import dataclass, field


@dataclass
class CarParams:
    mass_kg: float = 800.0          # UNVERIFIED: min mass + driver + mid-race fuel
    p_ice_w: float = 400e3          # ICE output (~400 kW reported for 2026)
    p_ers_max_w: float = 350e3      # MGU-K max deploy/harvest power (350 kW)
    harvest_cap_j: float = 8.5e6    # max ERS-K harvest per lap (8.5 MJ; 8 MJ at some events)
    soc_cap_j: float = 4.0e6        # UNVERIFIED: usable battery window
    regen_eff: float = 0.85         # UNVERIFIED: brake energy -> stored energy
    part_throttle_harvest_w: float = 120e3  # UNVERIFIED: ICE->battery charging off-throttle
    crr: float = 0.012              # rolling resistance coefficient
    rho: float = 1.18               # air density, kg/m^3 (override with weather)
    g: float = 9.81


@dataclass
class DetectParams:
    full_throttle: float = 98.0     # % throttle counted as flat out
    min_straight_s: float = 3.0     # shortest straight worth analysing
    accel_window_s: float = 1.2     # local regression window for dv/dt
    clip_drop_w: float = 120e3      # power drop that counts as clipping
    min_clip_s: float = 0.8         # clip must last this long
    early_clip_kmh: float = 8.0     # clip this much below usual => battery-limited
    closure: bool = True            # solve part-throttle harvest from energy balance
    mc_samples: int = 200           # Monte Carlo draws for uncertainty band


@dataclass
class Config:
    car: CarParams = field(default_factory=CarParams)
    detect: DetectParams = field(default_factory=DetectParams)
