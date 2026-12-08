"""Exact rational lower bounds for the floors (2) and (3) of the paper
(the floors (2) and (3) of the paper); pure Python 3.

Only rational arithmetic is used.  pi enters through the bounds
PI_LO < pi < PI_HI, and erf and exp through truncated alternating series
whose terms decrease in magnitude, with the sign of the truncation error
known and pi rounded in the direction that keeps every bound valid.
Intermediate values are rounded outward to multiples of 10^-40 to keep the
fractions small.

Floor (2):  pi * int_0^oo t (b/2 - t - c t^2)_+^2 dt, c = 3 pi/16.
  Replace c by 3 PI_HI/16, integrate the polynomial exactly up to a rational
  point below its root, and multiply by PI_LO.

Floor (3):  pi * int_0^{1/3} t F(t)_+^2 dt with
  F(t) = b/2 - (1 - A_b(t)) t - c(t) t^2,
  A_b(t) = [105/64 - 3b + erf(sqrt(pi) u)]/(pi u),  u = 1/2 (t<=1/4), 13/20,
  c(t) = 3pi/16 - [(3pi/2) erfc(2 sqrt(pi) t) + 2 pi t exp(-4 pi t^2)]/24.
  c is nonnegative and increasing and 1 - A_b > 0 on each piece, so on a
  cell [t0,t1] of a piece F(t) >= b/2 - (1 - A_lo) t1 - c_hi(t1) t1^2 =: f,
  and if f >= 0 the integral over the cell is at least f^2 (t1^2 - t0^2)/2.
Usage: python3 certify_floors.py
"""
from fractions import Fraction as Fr
from math import factorial

PI_LO = Fr(314159265358979, 10**14)
PI_HI = Fr(314159265358980, 10**14)
Q = 10**40


def down(x):
    return Fr((x.numerator * Q) // x.denominator, Q)


def up(x):
    return -down(-x)


def erf_sqrtpi(r, lower):
    """Bound for erf(sqrt(pi) r) = 2 sum_k (-1)^k pi^k r^(2k+1)/(k!(2k+1)).

    Valid for 0 <= r <= 2/3, where pi r^2 < 1.4 and the terms decrease in
    magnitude from k=0 on.  A partial sum ending with a negative term is a
    lower bound, one ending with a positive term an upper bound."""
    assert 0 <= r <= Fr(2, 3)
    last = 21 if lower else 20
    s = Fr(0)
    for k in range(last + 1):
        neg = k % 2 == 1
        # make negative terms larger and positive terms smaller for a lower bound
        p = (PI_HI if neg else PI_LO) if lower else (PI_LO if neg else PI_HI)
        term = 2 * p**k * r**(2 * k + 1) / (factorial(k) * (2 * k + 1))
        s += -term if neg else term
    return down(s) if lower else up(s)


def exp_neg_pi(y_over_pi, lower):
    """Bound for exp(-pi*y) with 0 <= pi*y < 2 (terms decrease from k=1 on)."""
    y_hi = PI_HI * y_over_pi
    assert y_hi < 2
    last = 31 if lower else 30
    s = Fr(0)
    for k in range(last + 1):
        neg = k % 2 == 1
        p = (PI_HI if neg else PI_LO) if lower else (PI_LO if neg else PI_HI)
        term = (p * y_over_pi)**k / factorial(k)
        s += -term if neg else term
    return down(s) if lower else up(s)


def floor5_certificate(b):
    a = b / 2
    c = 3 * PI_HI / 16
    f = lambda t: a - t - c * t * t
    # largest point of a fine rational grid at which f is still >= 0
    lo, hi = Fr(0), Fr(1)
    for _ in range(60):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if f(mid) >= 0 else (lo, mid)
    z = down(lo)
    assert f(z) >= 0
    # int_0^z t (a - t - c t^2)^2 dt, expanded
    prim = (a * a * z**2 / 2 - 2 * a * z**3 / 3 + (1 - 2 * a * c) * z**4 / 4
            + 2 * c * z**5 / 5 + c * c * z**6 / 6)
    return down(PI_LO * prim)


def floor6_certificate(b, cells_per_piece=3000):
    total = Fr(0)
    for u, t_lo, t_hi in ((Fr(1, 2), Fr(0), Fr(1, 4)), (Fr(13, 20), Fr(1, 4), Fr(1, 3))):
        numer = Fr(105, 64) - 3 * b + erf_sqrtpi(u, lower=True)
        assert numer > 0
        A_lo = down(numer / (PI_HI * u))
        assert 1 - A_lo > 0
        h = (t_hi - t_lo) / cells_per_piece
        for i in range(cells_per_piece):
            t0, t1 = t_lo + i * h, t_lo + (i + 1) * h
            r = 2 * t1
            erfc_lo = 1 - erf_sqrtpi(r, lower=False)
            exp_lo = exp_neg_pi(r * r, lower=True)
            assert erfc_lo >= 0 and exp_lo >= 0
            tail_lo = Fr(3, 2) * PI_LO * erfc_lo + PI_LO * r * exp_lo
            c_hi = up(3 * PI_HI / 16 - tail_lo / 24)
            assert c_hi >= 0
            f = down(b / 2 - (1 - A_lo) * t1 - c_hi * t1 * t1)
            if f > 0:
                total += f * f * (t1 * t1 - t0 * t0) / 2
    return down(PI_LO * total)


def main():
    assert PI_LO < Fr(355, 113) and Fr(333, 106) < PI_LO
    print('floor (2), exact rational lower bounds')
    for b in (Fr(5, 8), Fr(6277, 10000)):
        v = floor5_certificate(b)
        print(f'  b={b}: value >= {float(v):.10f}; exceeds 0.00207: {v > Fr(207, 100000)}')
    print('floor (3), exact rational lower bounds (3000 cells per piece)')
    for b, target in ((Fr(5, 8), Fr(413, 100000)), (Fr(6277, 10000), Fr(415, 100000)),
                      (Fr(6421, 10000), Fr(428, 100000))):
        v = floor6_certificate(b)
        print(f"  b={b}: value >= {float(v):.10f}; exceeds {float(target)}: {v > target}")
        print(f"    exact lower bound: {v.numerator}/{v.denominator}")
        assert v > target


if __name__ == '__main__':
    main()
