"""Independent checks of the deterministic and exact steps (pure Python 3).

1. Held-Karp optima for n <= 9 random points: monotonicity and the
   nearest-city insertion bound 0 <= T(S) - T(S-x) <= 2 dist(x, S-x), and the
   shortcut-gain bound T(S) - T(S-x) >= |x-U|+|x-V|-|U-V| (Lemma 1.6).
2. The four-neighbour inequality 2(T + L_2) >= sum_v (R_1+...+R_4) and the
   chord inequality |A-B| <= l_1 + l_2 - 2R_1 + R_1|U-V| on optimal and on
   random tours (Lemma 5.5).
3. The two remainder bounds and the directional mean of the minimised
   linear part (proof of Theorem 5.7).
4. The area of the ellipse in the proof of Lemma 1.6 against Monte Carlo.
5. Uniform marginals of the folded planted pair (Lemma 5.1).
6. Exact identity E[T g_k] = sum_j (-1)^(k-j) C(k,j) E_{h_j} T for random
   symmetric T on a finite cell space, and orthogonality of the copies
   (Lemmas 2.1, 4.1 and 4.3).
Usage: python3 check_geometry.py
"""
from fractions import Fraction as Fr
from functools import lru_cache
from itertools import combinations, product
from math import atan2, comb, cos, dist, pi, sin, sqrt
from random import Random


def held_karp_tour(pts):
    n = len(pts)
    d = [[dist(x, y) for y in pts] for x in pts]

    @lru_cache(None)
    def path(mask, end):
        rem = mask ^ (1 << end)
        if not rem:
            return d[0][end], (0, end)
        best = None
        for j in range(1, n):
            if rem & (1 << j):
                v, p = path(rem, j)
                v += d[j][end]
                if best is None or v < best[0]:
                    best = (v, p + (end,))
        return best
    full = (1 << n) - 2
    best = None
    for j in range(1, n):
        v, p = path(full, j)
        v += d[j][0]
        if best is None or v < best[0]:
            best = (v, p)
    return best[0], list(best[1])


def tour_len(pts, order):
    return sum(dist(pts[a], pts[b]) for a, b in zip(order, order[1:] + order[:1]))


def check_insertion(rng):
    count = 0
    for n in range(4, 10):
        for _ in range(25):
            pts = [(rng.random(), rng.random()) for _ in range(n)]
            T, order = held_karp_tour(pts)
            assert abs(T - tour_len(pts, order)) < 1e-12
            for pos, x in enumerate(order):
                rest = pts[:x] + pts[x + 1:]
                Tm = held_karp_tour(rest)[0] if n - 1 >= 3 else None
                near = min(dist(pts[x], q) for q in rest)
                U, V = pts[order[pos - 1]], pts[order[(pos + 1) % n]]
                gain = dist(pts[x], U) + dist(pts[x], V) - dist(U, V)
                assert -1e-12 <= T - Tm <= 2 * near + 1e-12
                assert T - Tm >= gain - 1e-12
                count += 1
    print('insertion and shortcut-gain bounds: deletions checked', count)


def nearest4(pts, i):
    return sorted(dist(pts[i], q) for j, q in enumerate(pts) if j != i)[:4]


def check_step_two(rng):
    count = 0
    for trial in range(400):
        n = 9 if trial < 100 else rng.randint(5, 40)
        pts = [(rng.random(), rng.random()) for _ in range(n)]
        if trial < 100:
            order = held_karp_tour(pts)[1]
        else:
            order = list(range(n))
            rng.shuffle(order)
        P = [pts[i] for i in order]
        T = sum(dist(P[i], P[(i + 1) % n]) for i in range(n))
        L2 = sum(dist(P[i], P[(i + 2) % n]) for i in range(n))
        near = sum(sum(nearest4(P, i)) for i in range(n))
        assert 2 * (T + L2) >= near - 1e-12
        for i in range(n):
            x, A, B = P[i], P[i - 1], P[(i + 1) % n]
            R1 = nearest4(P, i)[0]
            l1, l2 = dist(x, A), dist(x, B)
            U = ((A[0] - x[0]) / l1, (A[1] - x[1]) / l1)
            V = ((B[0] - x[0]) / l2, (B[1] - x[1]) / l2)
            assert dist(A, B) <= l1 + l2 - 2 * R1 + R1 * dist(U, V) + 1e-12
            count += 1
    print('four-neighbour inequality on 400 tours; chord inequality at', count, 'vertices')


def check_remainders(rng):
    worst1 = worst2 = -1.0
    for _ in range(200000):
        l = rng.uniform(1e-3, 3.0)
        a = rng.uniform(1e-3, 1.0)
        phi = rng.uniform(0, 2 * pi)
        x = (l, 0.0)
        w = (a * cos(phi), a * sin(phi))
        for s in (1, -1):
            rem = dist(x, (s * w[0], s * w[1])) - l + s * w[0]  # |x - s w| - l + s e.w
            worst1 = max(worst1, rem - a * a / (2 * l))
            if l > a:
                worst2 = max(worst2, rem - a * a * sin(phi)**2 / (2 * (l - a)))
    print('remainder bounds: max excess', worst1, worst2)
    # directional mean of |(e_A - e_B).w| equals (2/pi) a |e_A - e_B|
    tot, N = 0.0, 400000
    eA, eB = (1.0, 0.0), (cos(2.0), sin(2.0))
    diff = (eA[0] - eB[0], eA[1] - eB[1])
    for i in range(N):
        th = 2 * pi * (i + 0.5) / N
        tot += abs(diff[0] * cos(th) + diff[1] * sin(th))
    print('mean |(e_A-e_B).w| / |e_A-e_B| =', tot / N / sqrt(diff[0]**2 + diff[1]**2), ' 2/pi =', 2 / pi)


def check_ellipse(rng):
    for l, eps in ((0.3, 0.05), (1.0, 0.01), (0.05, 0.2)):
        p, q = (-l / 2, 0.0), (l / 2, 0.0)
        a = (l + eps) / 2
        b = sqrt(a * a - l * l / 4)
        hits, N = 0, 400000
        for _ in range(N):
            z = (rng.uniform(-a, a), rng.uniform(-b, b))
            hits += dist(z, p) + dist(z, q) < l + eps
        mc = hits / N * 4 * a * b
        formula = pi / 4 * (l + eps) * sqrt(eps * (2 * l + eps))
        print(f'ellipse area l={l} eps={eps}: Monte Carlo {mc:.5f} formula {formula:.5f}')


def fold(x):
    x %= 2.0
    return x if x <= 1 else 2 - x


def check_fold(rng):
    n, N, bins = 50, 400000, 5
    h1 = [[0] * bins for _ in range(bins)]
    h2 = [[0] * bins for _ in range(bins)]
    for _ in range(N):
        U = (rng.uniform(0, 2), rng.uniform(0, 2))
        r = 0.6 * sqrt(rng.random())  # uniform disk of radius 0.6
        th = rng.uniform(0, 2 * pi)
        V = (r * cos(th) / (2 * sqrt(n)), r * sin(th) / (2 * sqrt(n)))
        Y1 = (fold(U[0] - V[0]), fold(U[1] - V[1]))
        Y2 = (fold(U[0] + V[0]), fold(U[1] + V[1]))
        h1[min(int(Y1[0] * bins), bins - 1)][min(int(Y1[1] * bins), bins - 1)] += 1
        h2[min(int(Y2[0] * bins), bins - 1)][min(int(Y2[1] * bins), bins - 1)] += 1
    dev = max(abs(c * bins * bins / N - 1) for h in (h1, h2) for row in h for c in row)
    print('folded pair: max relative deviation of 25-cell marginal histograms', round(dev, 4))


def check_expansion(rng):
    # cells are M atoms with mass 1/M; n cities; T a random symmetric function
    for M, n, k in ((3, 4, 2), (3, 4, 3), (2, 5, 3), (3, 5, 4)):
        table = {}
        def T(x):
            key = tuple(sorted(x))
            if key not in table:
                table[key] = Fr(rng.randint(-50, 50), rng.randint(1, 7))
            return table[key]
        h = lambda xs: Fr(1) if len(xs) <= 1 else (Fr(M)**(len(xs) - 1) if len(set(xs)) == 1 else Fr(0))
        def g(xs):
            return sum((-1)**(k - j) * h(tuple(xs[i] for i in A))
                       for j in range(k + 1) for A in combinations(range(k), j))
        pts = list(product(range(M), repeat=n))
        w = Fr(1, M**n)
        lhs = sum(w * T(x) * g(x[:k]) for x in pts)
        rhs = sum((-1)**(k - j) * comb(k, j) * sum(w * T(x) * h(x[:j]) for x in pts) for j in range(k + 1))
        assert lhs == rhs
        # orthogonality of copies on distinct k-subsets and norm formula
        subs = list(combinations(range(n), k))
        for A in subs:
            for B in subs:
                ip = sum(w * g(tuple(x[i] for i in A)) * g(tuple(x[i] for i in B)) for x in pts)
                if A != B:
                    assert ip == 0
                else:
                    assert ip == Fr((M - 1)**k + (-1)**k * (M - 1), M)
    print('expansion identity, orthogonality and norm formula: exact, 4 cases')


if __name__ == '__main__':
    rng = Random(20261208)
    check_insertion(rng)
    check_step_two(rng)
    check_remainders(rng)
    check_ellipse(rng)
    check_fold(rng)
    check_expansion(rng)
