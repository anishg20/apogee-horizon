"""Extract model inputs from the first second of flight telemetry."""
import numpy as np
import pandas as pd

FEATURE_NAMES = ['max_accel', 'mean_accel', 'accel_std', 'alt_at_1s', 'est_velocity', 'v_squared']

def extract_features(df):
    mid = df[df['time'] <= 1.0]
    if len(mid) < 2:
        raise ValueError('At least two early telemetry samples are required')
    integrate = getattr(np, 'trapezoid', None) or np.trapz
    velocity = integrate(mid['accel'], mid['time'])
    return pd.DataFrame([{
        'max_accel': mid['accel'].max(),
        'mean_accel': mid['accel'].mean(),
        'accel_std': mid['accel'].std(),
        'alt_at_1s': mid['alt'].iloc[-1],
        'est_velocity': velocity,
        'v_squared': velocity ** 2,
    }], columns=FEATURE_NAMES)
