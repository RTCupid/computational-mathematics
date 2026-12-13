"""Половинное деление, простая итерация и два варианта метода Ньютона."""

import numpy as np


def norm(value):
    return float(np.max(np.abs(value)))


def check_parameters(tol, max_iter):
    if not np.isfinite(tol) or tol <= 0 or not isinstance(max_iter, int) or max_iter <= 0:
        raise ValueError("Нужны tol > 0 и целое max_iter > 0.")


def finite(value):
    value = np.asarray(value, dtype=float)
    if not np.isfinite(value).all():
        raise ArithmeticError("Получено нечисловое или бесконечное значение.")
    return value


def bisection(f, a, b, tol=1e-8, max_iter=1000):
    """Для непрерывной f: ошибка середины не больше половины длины отрезка."""
    check_parameters(tol, max_iter)
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("Нужен конечный отрезок a < b.")
    fa, fb = float(finite(f(a))), float(finite(f(b)))
    if fa == 0:
        return a, 0
    if fb == 0:
        return b, 0
    if np.signbit(fa) == np.signbit(fb):
        raise ValueError("На концах отрезка должны быть разные знаки.")
    for k in range(1, max_iter + 1):
        x = a + (b - a) / 2
        fx = float(finite(f(x)))
        if fx == 0 or (b - a) / 2 <= tol:
            return x, k
        if x == a or x == b:
            raise ArithmeticError("Достигнут предел машинной точности.")
        if np.signbit(fx) == np.signbit(fa):
            a, fa = x, fx
        else:
            b = x
    raise RuntimeError("Половинное деление: превышен предел итераций.")


def fixed_point(f, phi, x0, q, tol=1e-8, max_iter=1000):
    """q — доказанная оценка сжатия на области, сохраняемой отображением phi."""
    check_parameters(tol, max_iter)
    if not 0 <= q < 1:
        raise ValueError("Для сжатия требуется 0 <= q < 1.")
    x = finite(np.atleast_1d(x0))
    for k in range(1, max_iter + 1):
        next_x = finite(phi(x))
        error = q / (1 - q) * norm(next_x - x)
        x = next_x
        if error <= tol and norm(finite(f(x))) <= tol:
            return x, k
    raise RuntimeError("Простая итерация: превышен предел итераций.")


def newton(f, jacobian, x0, tol=1e-8, max_iter=1000, modified=False):
    """В модифицированном методе производная/якобиан фиксируется в x0."""
    check_parameters(tol, max_iter)
    x = finite(np.atleast_1d(x0))
    frozen = finite(np.atleast_2d(jacobian(x))) if modified else None
    for k in range(max_iter):
        residual = finite(np.atleast_1d(f(x)))
        if norm(residual) == 0:
            return x, k
        matrix = frozen if modified else finite(np.atleast_2d(jacobian(x)))
        # Решаем линейную систему для поправки, не обращая якобиан.
        delta = np.linalg.solve(matrix, residual)
        x = finite(x - delta)
        if norm(delta) <= tol and norm(finite(f(x))) <= tol:
            return x, k + 1
    raise RuntimeError("Метод Ньютона: превышен предел итераций.")


SCALARS = [
    dict(name="IV.12.3 а)", f=lambda x: 2*x**2 + 5*x - 3,
         jac=lambda x: 4*x + 5, phi=lambda x: (3 - 2*x**2)/5,
         bracket=(0., 0.8), x0=0.8, q=0.64, slope=5.),
    dict(name="IV.12.3 д)", f=lambda x: np.arctan(x - 1) + 2*x,
         jac=lambda x: 1/(1 + (x - 1)**2) + 2,
         phi=lambda x: -np.arctan(x - 1)/2,
         bracket=(0., 0.5), x0=0.5, q=0.4, slope=2.),
]


def system_4(z):
    x, y = z
    return np.array([np.sin(x + 1) - y - 1.2, 2*x + np.cos(y) - 2])


def jacobian_4(z):
    x, y = z
    return np.array([[np.cos(x + 1), -1], [2, -np.sin(y)]])


def phi_4(z):
    x, y = z
    return np.array([1 - np.cos(y)/2, np.sin(x + 1) - 1.2])


def system_6(z):
    x, y = z
    return np.array([np.sin(x) - y - 1.32, np.cos(y) - x + 0.85])


def jacobian_6(z):
    x, y = z
    return np.array([[np.cos(x), -1], [-1, -np.sin(y)]])


def phi_6(z):
    x, y = z
    return np.array([0.85 + np.cos(y), np.sin(x) - 1.32])


SYSTEMS = [
    dict(name="IV.12.4 а)", f=system_4, jac=jacobian_4, phi=phi_4,
         y=lambda x: np.sin(x + 1) - 1.2,
         reduced=lambda x: 2*x + np.cos(np.sin(x + 1) - 1.2) - 2,
         bracket=(0.5, 1.5), box=([0.5, -2.2], [1.5, -0.2]),
         x0=[0.6, -0.3], q=0.81, eps=1e-3),
    dict(name="IV.12.6 г)", f=system_6, jac=jacobian_6, phi=phi_6,
         y=lambda x: np.sin(x) - 1.32,
         reduced=lambda x: x - 0.85 - np.cos(np.sin(x) - 1.32),
         bracket=(1.7, 1.85), box=([1.7, -0.36], [1.85, -0.32]),
         x0=[1.75, -0.34], q=0.36, eps=1e-5),
]


def solve_methods(problem, tol=1e-10):
    """Одинаковые исходные данные для четырёх методов."""
    p = problem
    x, k = bisection(p.get("reduced", p["f"]), *p["bracket"], tol=tol)
    root = np.array([x, p["y"](x)]) if "y" in p else np.array([x])
    return {
        "Половинное деление": (root, k),
        "Простая итерация": fixed_point(p["f"], p["phi"], p["x0"], p["q"], tol),
        "Ньютон": newton(p["f"], p["jac"], p["x0"], tol),
        "Модифицированный Ньютон": newton(p["f"], p["jac"], p["x0"], tol, modified=True),
    }
