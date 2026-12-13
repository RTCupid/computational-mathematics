"""VII.9.5 а): формулы Ньютона–Котеса, правило Рунге и квадратуры Гаусса."""

import numpy as np
from numpy.polynomial import Polynomial


X = np.arange(9)/4
Y = np.array([1.000000, 0.989616, 0.958851, 0.908852, 0.841471,
              0.759188, 0.664997, 0.562278, 0.454649])


def check_values(y, h, minimum):
    y = np.asarray(y, dtype=float)
    if y.ndim != 1 or y.size < minimum or not np.isfinite(y).all():
        raise ValueError("Нужен одномерный массив конечных значений достаточной длины.")
    if not np.isfinite(h) or h <= 0:
        raise ValueError("Шаг должен быть конечным и положительным.")
    return y


def midpoint(y, h):
    """y — значения в серединах отрезков, h — длина каждого отрезка."""
    y = check_values(y, h, 1)
    return float(h*np.sum(y))


def trapezoid(y, h):
    """y — значения в узлах равномерной сетки, включая оба конца."""
    y = check_values(y, h, 2)
    return float(h*(y[0]/2 + np.sum(y[1:-1]) + y[-1]/2))


def simpson(y, h):
    y = check_values(y, h, 3)
    if len(y) % 2 != 1:
        raise ValueError("Для Симпсона требуется чётное число отрезков.")
    return float(h/3*(y[0] + y[-1] + 4*np.sum(y[1:-1:2]) + 2*np.sum(y[2:-1:2])))


def runge(coarse, fine, order):
    """Сетки с шагами 2h и h: уточнённый интеграл и оценка ошибки I_h."""
    if not np.isfinite([coarse, fine]).all() or order not in (2, 4):
        raise ValueError("Нужны конечные интегралы и порядок 2 или 4.")
    correction = (fine - coarse)/(2**order - 1)
    return fine + correction, abs(correction)


def gauss(f, a, b, points=4):
    """Гаусс–Лежандр по 2, 3 или 4 точкам с переносом [-1, 1] на [a, b]."""
    if not np.isfinite([a, b]).all() or a >= b:
        raise ValueError("Нужен конечный отрезок a < b.")
    if points == 2:
        nodes = np.array([-1., 1.])/np.sqrt(3)
        weights = np.ones(2)
    elif points == 3:
        nodes = np.array([-1., 0., 1.])*np.sqrt(3/5)
        weights = np.array([5., 8., 5.])/9
    elif points == 4:
        outer = np.sqrt((15 + 2*np.sqrt(30))/35)
        inner = np.sqrt((15 - 2*np.sqrt(30))/35)
        nodes = np.array([-outer, -inner, inner, outer])
        small, large = (18 - np.sqrt(30))/36, (18 + np.sqrt(30))/36
        weights = np.array([small, large, large, small])
    else:
        raise ValueError("Реализован Гаусс только по 2, 3 и 4 точкам.")
    values = np.asarray(f((a+b)/2 + (b-a)/2*nodes), dtype=float)
    if values.shape not in ((), nodes.shape) or not np.isfinite(values).all():
        raise ValueError("Функция должна возвращать конечные значения в узлах.")
    return float((b-a)/2*np.sum(weights*values))


def table_interpolant():
    """Полином степени 8 через таблицу: допущение для значений в узлах Гаусса."""
    return Polynomial.fit(X, Y, deg=len(X)-1)


def calculate():
    h = X[1] - X[0]
    rows = [
        ("Средние прямоугольники", 2*h, midpoint(Y[2::4], 4*h), midpoint(Y[1::2], 2*h), 2),
        ("Трапеции", h, trapezoid(Y[::2], 2*h), trapezoid(Y, h), 2),
        ("Симпсон", h, simpson(Y[::2], 2*h), simpson(Y, h), 4),
    ]
    results = []
    for name, step, coarse, fine, order in rows:
        refined, error = runge(coarse, fine, order)
        results.append(dict(method=name, h=step, coarse=coarse, fine=fine,
                            error=error, refined=refined))
    return results


if __name__ == "__main__":
    for result in calculate():
        print(f"{result['method']}: {result['fine']:.10f}; с уточнением {result['refined']:.10f}")
    p = table_interpolant()
    for n in (2, 3, 4):
        print(f"Гаусс, {n} точки: {gauss(p, X[0], X[-1], n):.10f}")
