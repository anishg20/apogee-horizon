"""Physical sanity, leakage boundaries, reproducibility and dashboard behavior."""
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from physics import simulate_rocket
from telemetry import extract_features
from models import generate_dataset


class ValidationTests(unittest.TestCase):
    def test_reproducible_flight(self):
        a, _ = simulate_rocket(seed=7, anomaly=True)
        b, _ = simulate_rocket(seed=7, anomaly=True)
        pd.testing.assert_frame_equal(a, b)

    def test_no_target_or_future_leakage(self):
        df, _ = simulate_rocket(seed=4)
        expected = extract_features(df)
        df.loc[df.time > 1, ["alt", "accel"]] = 1e9
        df["actual_apogee"] = -1e9
        df["true_alt"] = -1e9
        pd.testing.assert_frame_equal(expected, extract_features(df))

    def test_independent_datasets(self):
        a, _, _ = generate_dataset(20, seed=42)
        b, _, _ = generate_dataset(20, seed=2026)
        self.assertEqual(len(a.merge(b)), 0)

    def test_invalid_parameters(self):
        for kwargs in ({"mass_dry": 0}, {"burn_time": 0}, {"thrust": -1},
                       {"dt": 0}, {"cd": np.nan}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                simulate_rocket(**kwargs)

    def test_ground_support(self):
        df, _ = simulate_rocket(thrust=0, noise=False)
        self.assertEqual(df.actual_apogee.max(), 0)
        self.assertEqual(df.true_alt.min(), 0)

    def test_ballistic_apogee_and_convergence(self):
        # Constant-mass, no-drag analytical powered ascent followed by coast.
        mass, thrust, burn = 0.3, 10, 1.0
        acceleration = thrust / mass - 9.81
        expected = 0.5 * acceleration * burn**2 + (acceleration * burn)**2 / (2 * 9.81)
        errors = []
        for dt in (0.05, 0.01):
            df, _ = simulate_rocket(mass_dry=mass, propellant=0, thrust=thrust,
                                    burn_time=burn, cd=0, dt=dt, noise=False)
            errors.append(abs(df.actual_apogee.max() - expected))
        self.assertLess(errors[1], errors[0])
        self.assertLess(errors[1] / expected, 0.01)

    def test_faults_reduce_peak(self):
        nominal, _ = simulate_rocket(seed=5, noise=False)
        for kind in ("early_burnout", "high_drag"):
            fault, _ = simulate_rocket(seed=5, noise=False, anomaly=True, fault_type=kind)
            self.assertLess(fault.actual_apogee.max(), nominal.actual_apogee.max())

    def test_dashboard_launch_and_history(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"), default_timeout=30).run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state["flight_history"]), 1)
        app.sidebar.slider[0].set_value(45.0)
        app.sidebar.checkbox[0].check()
        app.sidebar.button[0].click().run()
        self.assertEqual(len(app.exception), 0)
        self.assertEqual(len(app.session_state["flight_history"]), 2)
        self.assertEqual(app.session_state["flight_history"][-1]["thrust"], 45.0)
        app.selectbox[0].select(app.selectbox[0].options[0]).run()
        self.assertEqual(len(app.exception), 0)
        next(b for b in app.button if b.label == "Clear History").click().run()
        self.assertEqual(len(app.session_state["flight_history"]), 1)
        self.assertEqual(len(app.exception), 0)
