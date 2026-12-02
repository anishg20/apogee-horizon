"""Vertical point-mass rocket dynamics with noisy altitude/acceleration sensors."""
import numpy as np
import pandas as pd


def simulate_rocket(mass_dry=0.3, propellant=0.1, thrust=35.0,
                    burn_time=1.5, cd=0.75, area=0.005, anomaly=False,
                    *, seed=None, fault_type=None, dt=0.05, noise=True):
    """Integrate until landing; actual_apogee is the noise-free sampled peak.

    Early burnout leaves unused propellant aboard. High drag applies throughout
    the flight. Pass a seed (or Generator) for reproducible sensor/fault draws.
    """
    values = [mass_dry, propellant, thrust, burn_time, cd, area, dt]
    if not np.isfinite(values).all() or mass_dry <= 0 or burn_time <= 0 or dt <= 0:
        raise ValueError("Parameters must be finite; mass, burn time and dt positive")
    if min(propellant, thrust, cd, area) < 0 or dt > 0.1:
        raise ValueError("Physical parameters must be nonnegative and dt <= 0.1")
    if fault_type not in (None, "early_burnout", "high_drag"):
        raise ValueError("Unknown fault type")
    rng = np.random.default_rng(seed)
    cutoff = burn_time
    if anomaly:
        fault_type = fault_type or rng.choice(["early_burnout", "high_drag"])
        if fault_type == "early_burnout":
            cutoff *= rng.uniform(0.3, 0.6)
        else:
            cd *= rng.uniform(2.5, 4.0)

    h = v = 0.0
    records = []
    for step in range(int(120 / dt) + 1):
        t = round(step * dt, 10)
        mass = mass_dry + propellant * (1 - min(t, cutoff) / burn_time)
        motor = thrust if t < cutoff else 0.0
        drag = 0.5 * 1.225 * v * abs(v) * cd * area
        accel = (motor - drag) / mass - 9.81
        if h <= 0 and v <= 0:
            accel = max(0.0, accel)  # launch-pad reaction force
        records.append({
            "time": t,
            "alt": max(0.0, h + (rng.normal(0, 0.5) if noise else 0)),
            "accel": accel + (rng.normal(0, 0.3) if noise else 0),
            "true_alt": h,
        })
        if t >= cutoff and h <= 0:
            break
        v += accel * dt
        h = max(0.0, h + v * dt)  # semi-implicit Euler
    else:
        raise ValueError("Flight exceeded the 120-second simulation limit")
    df = pd.DataFrame(records)
    df["actual_apogee"] = df["true_alt"].max()
    return df, bool(anomaly)
