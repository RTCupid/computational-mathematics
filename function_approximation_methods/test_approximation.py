"""Проверки интерполяции, прогонки, гладкости сплайна и МНК."""

from math import comb
import unittest

import numpy as np

from approximation import (POPULATION, YEARS, fit_models, least_squares,
                           newton_coefficients, newton_value, spline_moments,
                           spline_value, tridiagonal_solve)


class ApproximationTests(unittest.TestCase):
    def test_newton(self):
        x = np.array([-2., 0., 1., 3.])
        f = lambda t: 2*t**3 - t + 5
        points = np.array([-3., 0.5, 4.])
        np.testing.assert_allclose(newton_value(x, newton_coefficients(x, f(x)), points), f(points))
        # Независимая точная формула для равноотстоящих узлов в следующем узле.
        expected = sum((-1)**(9-i)*comb(10, i)*int(y) for i, y in enumerate(POPULATION))
        forecast = next(iter(fit_models().values()))(2010)*1e6
        self.assertAlmostEqual(float(forecast), expected, places=4)

    def test_tridiagonal(self):
        lower, diagonal, upper = np.array([1., -2.]), np.array([4., 5., 6.]), np.array([2., 1.])
        rhs = np.array([1., 2., 3.])
        originals = [v.copy() for v in (lower, diagonal, upper, rhs)]
        matrix = np.diag(diagonal) + np.diag(lower, -1) + np.diag(upper, 1)
        np.testing.assert_allclose(tridiagonal_solve(lower, diagonal, upper, rhs), np.linalg.solve(matrix, rhs))
        for value, original in zip((lower, diagonal, upper, rhs), originals):
            np.testing.assert_array_equal(value, original)
        np.testing.assert_allclose(tridiagonal_solve([], [2], [], [6]), [3])

    def test_spline(self):
        x, y = np.array([0., 0.5, 2., 3., 5.]), np.array([1., 2., -1., 3., 2.])
        m = spline_moments(x, y)
        np.testing.assert_allclose(spline_value(x, y, m, x), y)
        np.testing.assert_array_equal(m[[0, -1]], [0, 0])
        h, slopes = np.diff(x), np.diff(y)/np.diff(x)
        right_derivative = slopes + h*(m[:-1] + 2*m[1:])/6
        left_derivative = slopes - h*(2*m[:-1] + m[1:])/6
        np.testing.assert_allclose(right_derivative[:-1], left_derivative[1:], atol=1e-12)
        points = np.array([-1., 1., 6.])
        np.testing.assert_allclose(spline_value(x, 2*x+1, spline_moments(x, 2*x+1), points), 2*points+1)
        np.testing.assert_allclose(spline_value(x[:2], y[:2], spline_moments(x[:2], y[:2]), 1.), 3.)

    def test_population_and_least_squares(self):
        for model in list(fit_models().values())[:2]:
            np.testing.assert_allclose(model(YEARS)*1e6, POPULATION, atol=1e-4, rtol=0)
        spline_forecast = list(fit_models().values())[1](2010)*1e6
        self.assertAlmostEqual(float(spline_forecast), 2*POPULATION[-1]-POPULATION[-2], places=5)
        x, y = np.arange(10.), POPULATION/1e6
        matrix = np.vander(x, 3, increasing=True)
        residual = matrix @ least_squares(x, y) - y
        np.testing.assert_allclose(matrix.T @ residual, 0, atol=1e-8)
        np.testing.assert_allclose(least_squares(x, 1+2*x+3*x*x), [1, 2, 3], atol=1e-12)

    def test_invalid_input(self):
        with self.assertRaises(ValueError):
            newton_coefficients([0, 0], [1, 2])
        with self.assertRaises(ValueError):
            spline_moments([0, 1], [1, np.nan])
        with self.assertRaises(ValueError):
            least_squares([0, 1], [1, 2], degree=2)
        with self.assertRaises(ValueError):
            tridiagonal_solve([], [1, 2], [], [1, 2])
        with self.assertRaises(np.linalg.LinAlgError):
            tridiagonal_solve([1], [0, 1], [1], [1, 2])


if __name__ == "__main__":
    unittest.main()
