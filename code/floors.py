"""Floating-point evaluation of the constants in the paper (pure Python 3).

Prints:
  * limiting moments of the scaled nearest-neighbour distances (closed form
    and quadrature);
  * the tail expression used in c(t), against quadrature;
  * the floors (2) and (3) of the paper (Theorems 5.3 and 5.7; equations
    (2) and (3) of the paper) for
    several lower bounds b of the BHH constant;
  * the derivative in beta of beta/2 + t A_beta(t) at the two worst points;
  * the constants C_k and the optimised floor (1) of the paper (Remark 4.4) for small k;
  * the numerical constants in the proof of the deletion-gain lemma.
Usage: python3 floors.py
"""
from math import comb, erfc, exp, gamma, pi, sqrt


def simpson(f, a, b, n=20000):
    if n % 2:
        n += 1
    h = (b - a) / n
    s = f(a) + f(b)
    for i in range(1, n):
        s += (4 if i % 2 else 2) * f(a + i * h)
    return s * h / 3


def rho_density(j):
    # density of the distance from 0 to the j-th point of a unit Poisson process
    return lambda x: 2 * pi**j * x**(2 * j - 1) * exp(-pi * x * x) / gamma(j)


def moments():
    print('scaled nearest distances: E rho_j (closed form, quadrature)')
    for j in range(1, 5):
        closed = gamma(j + 0.5) / (gamma(j) * sqrt(pi))
        quad = simpson(lambda x: x * rho_density(j)(x), 0, 8)
        print(f'  j={j}  {closed:.12f}  {quad:.12f}')
    print('  sum_{j<=4} E rho_j =', sum(gamma(j + .5) / (gamma(j) * sqrt(pi)) for j in range(1, 5)), '= 105/32 =', 105 / 32)
    for j in (1, 2):
        closed = sqrt(pi) * gamma(j - 0.5) / gamma(j)
        quad = simpson(lambda x: rho_density(j)(x) / x if x > 0 else (2 * pi if j == 1 else 0), 0, 8)
        print(f'  E 1/rho_{j}: closed {closed:.12f} quad {quad:.12f}')
    print('  E rho_1^2 =', simpson(lambda x: x * x * rho_density(1)(x), 0, 8), ' 1/pi =', 1 / pi)
    for u in (0.5, 0.65):
        q = 2 * simpson(lambda x: (x - u) * rho_density(1)(x), u, 8)
        print(f'  2E(rho_1-{u})_+ = {q:.12f}  erfc(sqrt(pi)u) = {erfc(sqrt(pi) * u):.12f}')


def tail(r):
    return 1.5 * pi * erfc(sqrt(pi) * r) + pi * r * exp(-pi * r * r)


def tail_check():
    print('tail expression E sum_j 1[rho_j>=r]/rho_j (closed form, quadrature)')
    for r in (0.1, 0.3, 0.5, 2 / 3):
        quad = sum(simpson(lambda x: rho_density(j)(x) / x, r, 8) for j in (1, 2))
        print(f'  r={r:.4f}  {tail(r):.12f}  {quad:.12f}')


def floor5(b):
    a, c = b / 2, 3 * pi / 16
    root = 2 * a / (1 + sqrt(1 + 4 * c * a))
    f = lambda t: t * (a - t - c * t * t)**2
    return pi * simpson(f, 0, root), root


def A(t, b, u=None):
    if u is None:
        u = 0.5 if t <= 0.25 else 0.65
    return (1 + 105 / 64 - 3 * b - erfc(sqrt(pi) * u)) / (pi * u)


def c6(t):
    return 3 * pi / 16 - tail(2 * t) / 24


def F6(t, b, u=None):
    return b / 2 - (1 - A(t, b, u)) * t - c6(t) * t * t


def floor6(b):
    # u jumps at t=1/4, so integrate the two smooth pieces separately;
    # F6 stays positive on [0,1/3] for the b used (checked in main)
    g1 = lambda t: t * max(0.0, F6(t, b, 0.5))**2
    g2 = lambda t: t * max(0.0, F6(t, b, 0.65))**2
    return pi * (simpson(g1, 0, 0.25, 40000) + simpson(g2, 0.25, 1 / 3, 40000))


def deletion_gain_constants():
    # Lemma 1.6 (deletion gain): K = 72, gamma = 5e-18
    K, g = 72, 5e-18
    union = 3 * sqrt(5) * pi**2 / 2
    print('deletion gain: 3 sqrt5 pi^2/2 =', union, '<= 34;',
          '34 K^(7/2) gamma^(1/2) =', 34 * K**3.5 * sqrt(g), '<= 1/4;',
          '2*9/K =', 18 / K, '; gamma/2 =', g / 2)
    print('  E dist^2 constant 4/pi + 32/(pi e) =', 4 / pi + 32 / (pi * exp(1)), '<= 6')


def main():
    deletion_gain_constants()
    moments()
    tail_check()
    print('c(0) =', c6(0.0), ' pi/8 =', pi / 8, '  c(1/3) =', c6(1 / 3), ' 3pi/16 =', 3 * pi / 16)
    print('floor (2): b, support radius, value')
    for b in (5 / 8, 0.6277, 0.6421, 0.712):
        v, root = floor5(b)
        print(f'  {b}  {root:.10f}  {v:.13f}')
    print('floor (3): b, F(1/4-), F(1/4+), F(1/3), value')
    for b in (5 / 8, 0.6277, 0.6421, 0.712):
        print(f'  {b}  {F6(0.25, b):.6f}  {F6(0.25, b, 0.65):.6f}  {F6(1 / 3, b):.6f}  {floor6(b):.13f}')
    print('derivative in beta of beta/2 + t*A_beta(t): t=1/4 (u=1/2)', 0.5 - 3 * 0.25 / (pi * 0.5),
          '  t=1/3 (u=13/20)', 0.5 - 3 * (1 / 3) / (pi * 0.65))
    print('order-k constants: k, C_k, alternating sums, optimised floor of (1) at b=5/8')
    a = 5 / 16
    for k in range(2, 9):
        Ck = 2 * sqrt(2) * sum(comb(k, j) * (j - 1) for j in range(2, k + 1))
        alt = sum((-1)**(k - j) * comb(k, j) * (j - 1) for j in range(k + 1))
        altp = sum((-1)**(k - j) * comb(k, j) * max(j - 1, 0) for j in range(k + 1))
        r = (k - 1) * a / (k * Ck)
        val = r**(2 * k - 2) / gamma(k + 1) * (a - Ck * r)**2
        print(f'  k={k}  C_k={Ck:.6f}  sum(j-1)={alt}  sum(j-1)_+={altp} (-1)^k={(-1)**k}  floor={val:.6e}')


if __name__ == '__main__':
    main()
