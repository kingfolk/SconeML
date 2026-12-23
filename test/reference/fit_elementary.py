#!/usr/bin/env python3
"""Fit the polynomials of src/tensor/ElementaryF32.inc (Remez exchange).

Prints binary32 coefficients in ascending order and the relative error of each
fit. `elementary_contracts` measures the error of the complete functions.
"""
from decimal import Decimal, getcontext
import struct

getcontext().prec = 50
D = Decimal


def power(x, n):  # Decimal rejects 0**0
    return x**n if n else D(1)


def solve(matrix, right):
    size = len(right)
    rows = [row + [value] for row, value in zip(matrix, right)]
    for i in range(size):
        pivot = max(range(i, size), key=lambda j: abs(rows[j][i]))
        rows[i], rows[pivot] = rows[pivot], rows[i]
        for j in range(i + 1, size):
            factor = rows[j][i] / rows[i][i]
            rows[j] = [a - factor * b for a, b in zip(rows[j], rows[i])]
    result = [D(0)] * size
    for i in reversed(range(size)):
        known = sum(rows[i][j] * result[j] for j in range(i + 1, size))
        result[i] = (rows[i][size] - known) / rows[i][i]
    return result


def remez(target, weight, low, high, degree, steps=600):
    """Minimize the maximum of weight(x) * |target(x) - p(x)|."""
    import math
    low, high = D(low), D(high)
    count = degree + 2
    points = [(low + high) / 2 - (high - low) / 2 *
              D(math.cos(math.pi * i / (count - 1))) for i in range(count)]
    grid = [low + (high - low) * D(i) / steps for i in range(steps + 1)]
    values = [(x, target(x), weight(x)) for x in grid]
    for _ in range(12):
        rows = [[power(x, j) for j in range(degree + 1)] + [D(-1)**i / weight(x)]
                for i, x in enumerate(points)]
        *poly, _ = solve(rows, [target(x) for x in points])
        errors = [(w * (t - sum(c * power(x, j) for j, c in enumerate(poly))), x)
                  for x, t, w in values]
        # Largest error of each run of one sign.
        extrema = []
        for error, x in errors:
            if extrema and (extrema[-1][0] < 0) == (error < 0):
                if abs(error) > abs(extrema[-1][0]):
                    extrema[-1] = (error, x)
            else:
                extrema.append((error, x))
        while len(extrema) > count:
            extrema.pop(0 if abs(extrema[0][0]) < abs(extrema[-1][0]) else -1)
        if len(extrema) < count:
            break
        points = [x for _, x in extrema]
    return poly, max(abs(e) for e, _ in errors)


def series(term, x):
    total, n = D(0), 0
    while True:
        value = term(n) * power(x, n)
        total += value
        n += 1
        if n > 12 and abs(value) < D('1e-40'):
            return total


def exp_tail(r):  # (e^r - 1 - r - r^2/2) / r^3
    factorial = [D(1)]
    for i in range(1, 80):
        factorial.append(factorial[-1] * i)
    return series(lambda n: 1 / factorial[n + 3], r)


def log_tail(f):  # (log(1+f) - f + f^2/2) / f^3
    if abs(f) < D('0.05'):
        return series(lambda n: D(-1)**n / (n + 3), f)
    return ((1 + f).ln() - f + f * f / 2) / f**3


def tanh_tail(s):  # (tanh(x)/x - 1) / x^2 with s = x^2
    if s < D('1e-6'):
        return D(-1) / 3 + s * 2 / 15 - s * s * 17 / 315
    x = s.sqrt()
    a, b = x.exp(), (-x).exp()
    return ((a - b) / (a + b) / x - 1) / s


def show(name, fit):
    poly, error = fit
    print(f'{name}: relative error {float(error):.2e}')
    for c in poly:
        bits, = struct.unpack('<I', struct.pack('<f', float(c)))
        value, = struct.unpack('<f', struct.pack('<I', bits))
        print(f'  0x{bits:08x}u  {value:.9g}')


if __name__ == '__main__':
    show('exp', remez(exp_tail, lambda r: max(abs(r**3), D('1e-6')) / r.exp(),
                      '-0.3467', '0.3467', 3))
    show('log', remez(log_tail,
                      lambda f: max(abs(f * f * f / (1 + f).ln()), D('1e-6'))
                      if f else D('1e-6'), '-0.2930', '0.4143', 8))
    show('tanh', remez(tanh_tail, lambda s: max(s, D('1e-6')), 0, '0.31', 4))
