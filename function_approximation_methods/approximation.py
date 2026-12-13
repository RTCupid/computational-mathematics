"""Экстраполяция населения: Ньютон, натуральный кубический сплайн и МНК."""

import numpy as np


YEARS = np.arange(1910, 2001, 10)
POPULATION = np.array([92228496, 106021537, 123202624, 132164569, 151325798,
                       179323175, 203211926, 226545805, 248709873, 281421906])
REFERENCE_YEAR = 2010
REFERENCE = 308745538


def check_data(x, y):
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.ndim != 1 or len(x) < 2 or y.shape != x.shape:
        raise ValueError("Нужны одномерные x и y одинаковой длины >= 2.")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.any(np.diff(x) <= 0):
        raise ValueError("Данные должны быть конечными, узлы — строго возрастающими.")
    return x, y


def newton_coefficients(x, y):
    """Коэффициенты формы Ньютона — разделённые разности."""
    x, y = check_data(x, y)
    coefficients = y.copy()
    for order in range(1, len(x)):
        coefficients[order:] = (coefficients[order:] - coefficients[order-1:-1]) / (x[order:] - x[:-order])
    return coefficients


def newton_value(x, coefficients, points):
    points = np.asarray(points, dtype=float)
    value = np.full_like(points, coefficients[-1])
    for i in range(len(coefficients) - 2, -1, -1):
        value = coefficients[i] + (points - x[i]) * value
    return value


def tridiagonal_solve(lower, diagonal, upper, rhs):
    """Прогонка без выбора главного элемента; исходные массивы не меняются."""
    lower, diagonal, upper, rhs = [np.array(a, dtype=float, copy=True)
                                   for a in (lower, diagonal, upper, rhs)]
    n = diagonal.size
    if n == 0 or diagonal.shape != (n,) or rhs.shape != (n,) or lower.shape != (n-1,) or upper.shape != (n-1,):
        raise ValueError("Размеры диагоналей: n-1, n, n-1; правой части: n.")
    if not all(np.isfinite(a).all() for a in (lower, diagonal, upper, rhs)):
        raise ValueError("Коэффициенты должны быть конечными.")
    scale = max(np.max(np.abs(a), initial=0.) for a in (lower, diagonal, upper))
    threshold = np.finfo(float).eps * n * scale
    for i in range(n):
        if abs(diagonal[i]) <= threshold:
            raise np.linalg.LinAlgError("Нулевой или численно малый элемент прогонки.")
        if i < n - 1:
            factor = lower[i] / diagonal[i]
            diagonal[i+1] -= factor * upper[i]
            rhs[i+1] -= factor * rhs[i]
    result = np.empty(n)
    result[-1] = rhs[-1] / diagonal[-1]
    for i in range(n - 2, -1, -1):
        result[i] = (rhs[i] - upper[i] * result[i+1]) / diagonal[i]
    return result


def spline_moments(x, y):
    """Натуральный сплайн: моменты M_i=S''(x_i), M_0=M_n=0."""
    x, y = check_data(x, y)
    h = np.diff(x)
    moments = np.zeros(len(x))
    if len(x) > 2:
        slopes = np.diff(y) / h
        moments[1:-1] = tridiagonal_solve(
            h[1:-1], 2*(h[:-1] + h[1:]), h[1:-1], 6*np.diff(slopes))
    return moments


def spline_value(x, y, moments, points):
    """Вне сетки продолжается кубический полином крайнего интервала."""
    points = np.asarray(points, dtype=float)
    i = np.clip(np.searchsorted(x, points, side="right") - 1, 0, len(x) - 2)
    h = x[i+1] - x[i]
    a, b = (x[i+1] - points)/h, (points - x[i])/h
    return (a*y[i] + b*y[i+1]
            + ((a**3 - a)*moments[i] + (b**3 - b)*moments[i+1])*h**2/6)


def least_squares(x, y, degree=2):
    """Полином малой степени; lstsq не формирует нормальные уравнения."""
    x, y = check_data(x, y)
    if not isinstance(degree, int) or not 0 <= degree < len(x):
        raise ValueError("Степень должна быть целой: 0 <= degree < числа узлов.")
    matrix = np.vander(x, degree + 1, increasing=True)
    coefficients, _, rank, _ = np.linalg.lstsq(matrix, y, rcond=None)
    if rank != degree + 1:
        raise np.linalg.LinAlgError("Матрица МНК имеет неполный ранг.")
    return coefficients


def fit_models():
    """Аргумент моделей — год, результат — население в миллионах."""
    x, y = (YEARS - YEARS[0])/10, POPULATION/1e6
    coefficients = newton_coefficients(x, y)
    moments = spline_moments(x, y)
    trend = least_squares(x, y)
    return {
        "Ньютон (степень 9)": lambda year: newton_value(x, coefficients, (np.asarray(year)-YEARS[0])/10),
        "Кубический сплайн": lambda year: spline_value(x, y, moments, (np.asarray(year)-YEARS[0])/10),
        "МНК (степень 2)": lambda year: np.polynomial.polynomial.polyval((np.asarray(year)-YEARS[0])/10, trend),
    }


if __name__ == "__main__":
    for name, model in fit_models().items():
        prediction = float(model(REFERENCE_YEAR))*1e6
        print(f"{name}: {prediction:.0f} чел.; ошибка {abs(prediction-REFERENCE):.0f} чел.")
