"""Проверки точности квадратур, порядков сходимости и табличного расчёта."""

import unittest

import numpy as np

from integration import (X, Y, calculate, gauss, midpoint, runge, simpson,
                         table_interpolant, trapezoid)


class IntegrationTests(unittest.TestCase):
    def test_newton_cotes_exactness(self):
        x, h = np.linspace(0, 2, 9), 0.25
        self.assertAlmostEqual(midpoint(3*(x[:-1]+h/2)+2, h), 10)
        self.assertAlmostEqual(trapezoid(3*x+2, h), 10)
        self.assertAlmostEqual(simpson(x**3+2*x, h), 8)

    def test_convergence_orders(self):
        for method, order in [(midpoint, 2), (trapezoid, 2), (simpson, 4)]:
            errors = []
            for n in (16, 32):
                x = (np.arange(n)+0.5)/n if method is midpoint else np.linspace(0, 1, n+1)
                errors.append(abs(method(np.exp(x), 1/n) - np.expm1(1)))
            self.assertAlmostEqual(errors[0]/errors[1], 2**order, delta=0.02)

    def test_gauss_exactness(self):
        for n in (2, 3, 4):
            for a, b in [(-1., 1.), (0.5, 2.)]:
                for degree in range(2*n):
                    with self.subTest(points=n, degree=degree, interval=(a, b)):
                        exact = (b**(degree+1)-a**(degree+1))/(degree+1)
                        self.assertAlmostEqual(gauss(lambda x: x**degree, a, b, n), exact, places=11)
            self.assertAlmostEqual(gauss(lambda x: 2., 1, 4, n), 6.)

    def test_table_and_runge(self):
        p = table_interpolant()
        np.testing.assert_allclose(p(X), Y, atol=1e-12, rtol=0)
        results = calculate()
        self.assertAlmostEqual(results[1]['fine'], 1.603144375, places=12)
        self.assertAlmostEqual(results[1]['refined'], results[2]['fine'], places=12)
        # Для x^2 ведущая ошибка трапеций устраняется полностью.
        coarse = trapezoid(np.linspace(0, 1, 5)**2, 0.25)
        fine = trapezoid(np.linspace(0, 1, 9)**2, 0.125)
        refined, error = runge(coarse, fine, 2)
        self.assertAlmostEqual(refined, 1/3)
        self.assertAlmostEqual(error, abs(fine-1/3))

    def test_invalid_input(self):
        for operation in [lambda: simpson([1, 2, 3, 4], 0.1),
                          lambda: trapezoid([1], 0.1),
                          lambda: midpoint([1, np.nan], 0.1),
                          lambda: midpoint([1], 0),
                          lambda: gauss(np.exp, 0, 1, 5),
                          lambda: gauss(np.exp, 1, 0),
                          lambda: gauss(lambda x: np.nan, 0, 1),
                          lambda: runge(1, 2, 0)]:
            with self.assertRaises(ValueError):
                operation()


if __name__ == "__main__":
    unittest.main()
