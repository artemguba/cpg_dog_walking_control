"""Statistical checks and short tests on the actual INTELS neural core."""
import unittest
from unittest.mock import patch

import numpy as np

from . import theory as t


class TheoryTests(unittest.TestCase):
    def test_covariance(self):
        k = np.array([[1., -1.], [1., 1.]])
        rho = np.exp(-1.)
        np.testing.assert_allclose(t.covariance(k, 20., 2.),
                                   np.diag([8*(1-rho), 8*(1+rho)]), atol=1e-14)
        with self.assertRaises(ValueError):
            t.covariance(k, 0, 1.)

    def test_stationary_and_mc(self):
        draws = t.stationary_ou(np.random.default_rng(814), 30000, 4, 80., .7)
        np.testing.assert_allclose(np.cov(draws.T), t.covariance(np.eye(4), 80., .7),
                                   atol=.015)
        self.assertTrue(np.all(t.stationary_ou(np.random.default_rng(1), 2, 5, 80, 0.) == 0))
        with self.assertRaises(ValueError):
            t.stationary_ou(np.random.default_rng(), 1, 1, 10., -1)

    def test_missing_and_slipped_bursts(self):
        # Known 300 ms pre-stimulus period. A late/missing second event
        # must not be repaired by assigning a different index.
        trace = np.broadcast_to(np.array([300., 600., 1000., 1300., 1600.])[:, None, None],
                                (5, 4, 4)).copy()
        trace[2:, 1, 0] -= 2.
        trace[2:, 2, 0] += 150.
        trace[3:, 3, 0] = 1000.
        shifts, periods = t.score(trace)
        np.testing.assert_array_equal(periods, np.full(4, 300.))
        np.testing.assert_allclose(shifts[:, 0], [0., 2., np.nan, np.nan])
        np.testing.assert_array_equal(shifts[:, 1:], 0.)

    def test_linear_response_and_missing_denominators(self):
        x, labels = t.design(5)
        kernel = np.random.default_rng(8).normal(size=(4, t.STEPS))
        period = np.array([300., 320., 310., 315.])
        shifts = (x @ kernel.T) * period / (2*np.pi)
        ks, rows = t.response(x, labels, shifts, period)
        for k in ks:
            np.testing.assert_allclose(k, kernel)
        self.assertLess(max(r["prediction_rmse_rad"] for r in rows), 1e-13)
        shifts[1, 0] = np.nan
        shifts[-1, 0] = np.nan
        _, rows = t.response(x, labels, shifts, period)
        self.assertIsNone(rows[0]["predicted_rel_mse_rad2"])
        self.assertEqual(rows[-1]["matched"], 4)
        self.assertEqual(rows[-1]["trials"], 5)

    def test_common_advance_does_not_change_interleg_phase(self):
        x, labels = t.design(4)
        period = np.array([300., 320., 310., 315.])
        shifts = np.zeros((len(labels), 4))
        shifts[-1] = period / (2*np.pi) * .1
        _, rows = t.response(x, labels, shifts, period)
        last = rows[-1]
        self.assertAlmostEqual(last["prediction_rmse_rad"], .05)
        self.assertAlmostEqual(last["zero_predictor_rmse_rad"], .05)
        self.assertAlmostEqual(last["relative_prediction_rmse_rad"], 0.)
        self.assertAlmostEqual(last["relative_zero_rmse_rad"], 0.)

    def test_real_izh_pair(self):
        # Shortened time window, same 0.05/0.1/5 ms clocks and Izh reset rules.
        with patch.object(t, "T0_MS", 0), patch.object(t, "END_MS", 25):
            x = np.zeros((3, t.STEPS))
            x[2, 0] = 1.
            trace, initial, applied = t.simulate(x)
        self.assertEqual(trace.shape, (5, 3, 4))
        self.assertEqual(initial.shape, (8,))
        np.testing.assert_array_equal(x, applied)
        np.testing.assert_array_equal(trace[:, 0], trace[:, 1])
        self.assertTrue(np.isfinite(trace[-1, 0]).any())
        self.assertFalse(np.array_equal(trace[:, 0], trace[:, 2]))


if __name__ == "__main__":
    unittest.main()
