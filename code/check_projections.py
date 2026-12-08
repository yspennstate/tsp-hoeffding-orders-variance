"""Exact finite checks for the cell projections of Lemma 4.1, the planted law of Section 3, and the insertion bounds of Lemma 2.2."""
from collections import Counter
from fractions import Fraction
from functools import lru_cache
from itertools import combinations, permutations, product
from math import comb, dist, pi, sqrt
from random import Random


def tour_length(points, order):
    return sum(dist(points[i], points[j]) for i,j in zip(order, order[1:] + order[:1]))


def held_karp(points):
    n = len(points)
    if n < 2:
        return 0.0
    d = [[dist(x,y) for y in points] for x in points]
    @lru_cache(None)
    def path(mask,end):
        rem = mask ^ (1 << end)
        if not rem:
            return d[0][end]
        return min(path(rem,j)+d[j][end] for j in range(1,n) if rem & (1<<j))
    full = (1<<n)-2
    return min(path(full,j)+d[j][0] for j in range(1,n))


def planted_density(labels, m):
    if not labels:
        return 1
    return m**(len(labels)-1) if all(x==labels[0] for x in labels) else 0


def projected_density(labels,m):
    k = len(labels)
    return sum((-1)**(k-j)*planted_density(s,m)
               for j in range(k+1) for s in combinations(labels,j))


def check_cells(m,k):
    vals = {x: projected_density(x,m) for x in product(range(m),repeat=k)}
    for prefix in product(range(m),repeat=k-1):
        assert sum(vals[prefix+(j,)] for j in range(m))==0
    norm = Fraction(sum(v*v for v in vals.values()),m**k)
    assert norm == Fraction((m-1)**k+(-1)**k*(m-1),m)
    linear = sum((-1)**(k-j)*comb(k,j)*max(0,j-1) for j in range(k+1))
    assert linear == (-1)**k
    print('cell norm',m,k,norm)


def check_planted_law(m,n):
    # Mix over the old independent labels, the anchor, and the new label index.
    mass = Counter()
    for old in product(range(m),repeat=n-1):
        for anchor in old:
            for i in range(n):
                mass[old[:i]+(anchor,)+old[i:]] += 1
    total = sum(mass.values())
    for x in product(range(m), repeat=n):
        target = sum(planted_density(xy,m) for xy in combinations(x,2))
        assert Fraction(mass[x]*m**n,total) == Fraction(target,comb(n,2))
    print('planted laws',m,n,'passed')


def check_tours():
    rng = Random(5093)
    for n in range(4,9):
        for _ in range(5):
            pts=[(rng.random(),rng.random()) for j in range(n)]
            brute=min(tour_length(pts,(0,)+p) for p in permutations(range(1,n)))
            assert abs(brute-held_karp(pts)) < 1e-12
            for j in range(1,n):
                other=pts[:j]+pts[j+1:]
                assert -1e-12<=brute-held_karp(other)<=2*dist(pts[0],pts[j])+1e-12
    print('25 optima and all specified shortcuts passed')


def cone_floor(beta):
    a = beta/2
    c = 3*pi/16
    end = 2*a/(1+sqrt(1+4*c*a))
    # Integrate the polynomial, then recheck with midpoint quadrature.
    val = pi*(a*a*end**2/2-2*a*end**3/3+(1-2*a*c)*end**4/4
              +2*c*end**5/5+c*c*end**6/6)
    step=end/10000
    direct=pi*step*sum((i+.5)*step*(a-(i+.5)*step-c*((i+.5)*step)**2)**2 for i in range(10000))
    assert abs(direct-val)<1e-9
    print('beta, support radius, variance floor',beta,end,val)


if __name__=='__main__':
    for m in [2,3,4]:
        for k in [2,3,4,5]:
            check_cells(m,k)
    for m,n in [(2,5),(3,4),(4,4)]:
        check_planted_law(m,n)
    check_tours()
    cone_floor(5/8)
    cone_floor(.712)
