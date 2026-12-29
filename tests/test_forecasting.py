"""Unit tests: python -m unittest discover -s tests -v (from repo root)."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from forecasting import (  # noqa: E402
    classical_decomposition,
    holt_linear_trend,
    mae,
    mape,
    naive_forecast,
    rmse,
    seasonal_naive_forecast,
    simple_exponential_smoothing,
)


class TestMetrics(unittest.TestCase):
    def test_mae_and_rmse_known_values(self):
        actual = np.array([10.0, 20.0, 30.0])
        predicted = np.array([12.0, 18.0, 30.0])
        self.assertAlmostEqual(mae(actual, predicted), 4.0 / 3.0)
        self.assertAlmostEqual(rmse(actual, predicted), np.sqrt(8.0 / 3.0))

    def test_mape_excludes_zero_actuals_instead_of_inf(self):
        # Percentage error is undefined at zero; it must not poison the
        # whole metric with inf.
        result = mape(np.array([0.0, 100.0]), np.array([5.0, 110.0]))
        self.assertAlmostEqual(result, 10.0)

    def test_mape_all_zero_actuals_raises(self):
        with self.assertRaises(ValueError):
            mape(np.array([0.0, 0.0]), np.array([1.0, 2.0]))


    def test_metrics_reject_length_mismatch_instead_of_broadcasting(self):
        # NumPy would broadcast the single prediction against all three
        # actuals and return a believable score for a broken forecast.
        actual = np.array([10.0, 20.0, 30.0])
        for metric in (mae, rmse, mape):
            with self.assertRaises(ValueError):
                metric(actual, np.array([12.0]))
            with self.assertRaises(ValueError):
                metric(actual, np.array([[12.0], [18.0], [30.0]]))
            with self.assertRaises(ValueError):
                metric(np.array([]), np.array([]))


class TestBaselines(unittest.TestCase):
    def test_naive_repeats_last_value_for_full_horizon(self):
        out = naive_forecast(np.array([1.0, 2.0, 7.0]), horizon=4)
        self.assertEqual(out.tolist(), [7.0, 7.0, 7.0, 7.0])

    def test_seasonal_naive_tiles_last_season(self):
        train = np.arange(1.0, 25.0)  # two years of monthly data
        out = seasonal_naive_forecast(train, horizon=14, period=12)
        self.assertEqual(len(out), 14)
        self.assertEqual(out[:12].tolist(), list(range(13, 25)))
        self.assertEqual(out[12:].tolist(), [13.0, 14.0])

    def test_seasonal_naive_shorter_than_one_season_raises(self):
        # Previously this silently returned fewer points than the horizon.
        with self.assertRaises(ValueError):
            seasonal_naive_forecast(np.array([1.0, 2.0, 3.0]), horizon=12)


class TestSmoothingAndDecomposition(unittest.TestCase):
    def test_ses_with_alpha_one_equals_last_value(self):
        out = simple_exponential_smoothing(
            np.array([3.0, 5.0, 9.0]), horizon=3, alpha=1.0
        )
        self.assertEqual(out.tolist(), [9.0, 9.0, 9.0])

    def test_holt_extrapolates_a_perfect_line(self):
        train = np.array([10.0, 12.0, 14.0, 16.0, 18.0])
        out = holt_linear_trend(train, horizon=3, alpha=0.5, beta=0.5)
        np.testing.assert_allclose(out, [20.0, 22.0, 24.0], atol=1e-9)

    def test_decomposition_seasonal_indices_sum_to_zero(self):
        t = np.arange(60)
        y = 100 + 0.5 * t + 10 * np.sin(2 * np.pi * t / 12)
        parts = classical_decomposition(y, period=12)
        self.assertAlmostEqual(parts["seasonal_indices"].sum(), 0.0, places=9)
        # Reconstruction holds wherever the centred trend is defined.
        defined = ~np.isnan(parts["trend"])
        np.testing.assert_allclose(
            parts["trend"][defined]
            + parts["seasonal"][defined]
            + parts["residual"][defined],
            y[defined],
        )


if __name__ == "__main__":
    unittest.main()
