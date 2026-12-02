"""Reproducible flight-level datasets and tree-based estimators."""
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from physics import simulate_rocket
from telemetry import extract_features, FEATURE_NAMES


def generate_dataset(n=500, seed=42):
    """Sample the dashboard envelope; 80% nominal, 10% each fault type."""
    rng = np.random.default_rng(seed)
    rows, targets, labels = [], [], []
    for i in range(n):
        kind = "nominal" if i % 10 < 8 else (
            "early_burnout" if i % 10 == 8 else "high_drag")
        df, _ = simulate_rocket(
            thrust=rng.uniform(20, 50), burn_time=rng.uniform(0.5, 2),
            anomaly=kind != "nominal", fault_type=None if kind == "nominal" else kind,
            seed=rng,
        )
        rows.append(extract_features(df))
        targets.append(df["actual_apogee"].iloc[0])
        labels.append(kind)
    return pd.concat(rows, ignore_index=True), np.array(targets), np.array(labels)


def fit_models(X, y, labels):
    rf = RandomForestRegressor(n_estimators=100, random_state=42).fit(X, y)
    # Learn normal support only; injected faults are never used to fit the detector.
    iso = IsolationForest(contamination=0.05, random_state=42).fit(X[labels == "nominal"])
    return rf, iso


def train_models():
    rf, iso = fit_models(*generate_dataset())
    return rf, iso, FEATURE_NAMES.copy()
