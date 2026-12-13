"""Проверки решений, производных и неуспешной остановки."""

import unittest

import numpy as np

from nonlinear import (SCALARS, SYSTEMS, bisection, fixed_point, newton,
                       norm, solve_methods)


class NonlinearTests(unittest.TestCase):
    def test_solutions_and_accuracy(self):
        for p in SCALARS + SYSTEMS:
            for name, (x, _) in solve_methods(p).items():
                with self.subTest(problem=p["name"], method=name):
                    self.assertLess(norm(p["f"](x)), 1e-8)
                    if "box" in p:
                        low, high = map(np.array, p["box"])
                        self.assertTrue(np.all((low <= x) & (x <= high)))
                        error = norm(p["phi"](x) - x) / (1 - p["q"])
                        self.assertLess(error, p["eps"])
                    else:
                        self.assertLess(norm(p["f"](x)) / p["slope"], 1e-8)
                        if p is SCALARS[0]:
                            self.assertLess(abs(x[0] - 0.5), 1e-8)

    def test_jacobians(self):
        for p in SCALARS + SYSTEMS:
            x = np.atleast_1d(p["x0"])
            steps = 1e-5 * np.eye(len(x))
            numerical = np.column_stack([(p["f"](x+h) - p["f"](x-h))/2e-5 for h in steps])
            np.testing.assert_allclose(np.atleast_2d(p["jac"](x)), numerical, atol=1e-8)

    def test_bisection(self):
        x, _ = bisection(lambda x: x*x - 2, 0, 2, tol=1e-9)
        self.assertLessEqual(abs(x - np.sqrt(2)), 1e-9)
        self.assertEqual(bisection(lambda x: x, 0, 1), (0, 0))
        with self.assertRaises(ValueError):
            bisection(lambda x: x*x + 1, -1, 1)

    def test_failures_are_reported(self):
        with self.assertRaises(np.linalg.LinAlgError):
            newton(lambda x: x*x + 1, lambda x: 2*x, 0.)
        with self.assertRaises(RuntimeError):
            newton(lambda x: x*x - 2, lambda x: 2*x, 1., max_iter=1)
        with self.assertRaises(RuntimeError):
            fixed_point(lambda x: x, lambda x: x/2, 1., 0.5, max_iter=1)
        with self.assertRaises(ArithmeticError):
            bisection(lambda x: np.nan, 0, 1)
        with self.assertRaises(ValueError):
            fixed_point(lambda x: x, lambda x: x, 1., 1.)
        with self.assertRaises(ValueError):
            bisection(lambda x: x, -1, 1, tol=0)


if __name__ == "__main__":
    unittest.main()
