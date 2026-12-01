"""Binary64 outward interval arithmetic used by Appendix B.

Each arithmetic result is expanded by one ``nextafter`` step. Correctness
assumes correctly rounded IEEE-754 basic operations and sqrt with gradual
underflow. There are no BLAS reductions or optimizer dependencies here.
"""
from __future__ import annotations

import numpy as np


def down(x):
    return np.nextafter(x, -np.inf)


def up(x):
    return np.nextafter(x, np.inf)


def point(x):
    """An exact stored binary64 number, without an additional rounding step."""
    x = np.asarray(x, dtype=np.float64)
    return x, x


def add(a, b):
    return down(a[0] + b[0]), up(a[1] + b[1])


def neg(a):
    return -a[1], -a[0]


def sub(a, b):
    return add(a, neg(b))


def mul(a, b):
    products = np.broadcast_arrays(a[0]*b[0], a[0]*b[1], a[1]*b[0], a[1]*b[1])
    return down(np.minimum.reduce(products)), up(np.maximum.reduce(products))


def div(a, b):
    if np.any((b[0] <= 0) & (b[1] >= 0)):
        raise ArithmeticError('Interval denominator contains zero')
    return mul(a, (down(1/b[1]), up(1/b[0])))


def square(a):
    lower = np.minimum(a[0]*a[0], a[1]*a[1])
    lower = np.where((a[0] <= 0) & (a[1] >= 0), 0, down(lower))
    return lower, up(np.maximum(a[0]*a[0], a[1]*a[1]))


def sqrt(a):
    if np.any(a[1] < 0):
        raise ArithmeticError('Negative square-root interval')
    return np.maximum(0, down(np.sqrt(np.maximum(0, a[0])))), up(np.sqrt(a[1]))


def take(a, index):
    return a[0][index], a[1][index]


def reshape(a, shape):
    return a[0].reshape(shape), a[1].reshape(shape)


def isum(a, axis=0):
    """Sequential sum with outward rounding at every addition."""
    lower, upper = np.moveaxis(a[0], axis, 0), np.moveaxis(a[1], axis, 0)
    result = point(np.zeros(lower.shape[1:]))
    for i in range(len(lower)):
        result = add(result, (lower[i], upper[i]))
    return result


def cadd(a, b):
    return add(a[0], b[0]), add(a[1], b[1])


def csub(a, b):
    return sub(a[0], b[0]), sub(a[1], b[1])


def cmul(a, b):
    return sub(mul(a[0], b[0]), mul(a[1], b[1])), add(mul(a[0], b[1]), mul(a[1], b[0]))


def cscale(a, b):
    return mul(a[0], b), mul(a[1], b)


def creshape(a, shape):
    return reshape(a[0], shape), reshape(a[1], shape)


def ctake(a, index):
    return take(a[0], index), take(a[1], index)


def czero(shape):
    # Independent endpoints permit indexed updates without aliasing bounds.
    return ((np.zeros(shape), np.zeros(shape)),
            (np.zeros(shape), np.zeros(shape)))


def finite(a):
    if not np.all(np.isfinite(a[0])) or not np.all(np.isfinite(a[1])):
        raise ArithmeticError('Nonfinite interval endpoint')
    if np.any(a[0] > a[1]):
        raise ArithmeticError('Reversed interval endpoints')
    return a
