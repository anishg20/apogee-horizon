import unittest
import numpy as np
import pandas as pd
from physics import simulate_rocket
from telemetry import extract_features, FEATURE_NAMES
from models import train_models

class CoreTests(unittest.TestCase):
    def test_simulation(self):
        df, anomaly = simulate_rocket()
        self.assertFalse(anomaly)
        self.assertTrue(df['time'].is_monotonic_increasing)
        self.assertTrue((df['alt'] >= 0).all())
        self.assertAlmostEqual(df['actual_apogee'].iloc[0], df['true_alt'].max())

    def test_features(self):
        df = pd.DataFrame({'time': [0, 0.5, 1, 2], 'accel': [2, 2, 2, 100], 'alt': [0, 1, 2, 100]})
        features = extract_features(df)
        self.assertEqual(list(features.columns), FEATURE_NAMES)
        self.assertAlmostEqual(features['est_velocity'].iloc[0], 2)
        self.assertEqual(features['max_accel'].iloc[0], 2)

    def test_models(self):
        rf, iso, _ = train_models()
        df, _ = simulate_rocket()
        features = extract_features(df)
        self.assertTrue(np.isfinite(rf.predict(features)).all())
        self.assertIn(iso.predict(features)[0], [-1, 1])

if __name__ == '__main__':
    unittest.main()
