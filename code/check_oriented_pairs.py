"""Two independent evaluations of the oriented planted-pair lower floor."""
from fractions import Fraction as F
from math import dist, erf, erfc, exp, factorial, pi, sqrt
from random import Random


def cone(t, beta):
    u = .5 if t <= .25 else .65
    orient=(1+105/64-3*beta-erfc(sqrt(pi)*u))/(pi*u)
    tail=1.5*pi*erfc(2*sqrt(pi)*t)+2*pi*t*exp(-4*pi*t*t)
    return max(0,beta/2-(1-orient)*t-(3*pi/16-tail/24)*t*t)


def approximate(beta, N):
    step=1/(3*N)
    return pi*step*sum(((j+.5)*step)*cone((j+.5)*step,beta)**2 for j in range(N))


def certified():
    # Lower bound the two smooth pieces by smaller rational quadratics.
    b=F(6421,10000)
    plo=F(333,106); phi=F(22,7)
    total=F(0)
    for u,lo,hi,v in [(F(1,2),F(0),F(1,4),F(680,1000)),
                       (F(13,20),F(1,4),F(1,3),F(702,1000))]:
        # The alternating erf(sqrt(pi)*u) series decreases in magnitude;
        # end at a negative term and use directed pi bounds termwise.
        erf_low=sum(2*(-1)**k*(phi if k%2 else plo)**k*u**(2*k+1)
                    / (factorial(k)*(2*k+1)) for k in range(12))
        numer=F(105,64)-3*b+erf_low
        assert numer>0 and 1-numer/(phi*u)<=v
        a=b/2;c=F(59,100)
        assert 3*phi/16<c and a-v*hi-c*hi**2>0
        def primitive(z):
            return (a*a*z*z/2-2*a*v*z**3/3+(v*v-2*a*c)*z**4/4
                    +2*v*c*z**5/5+c*c*z**6/6)
        total+=plo*(primitive(hi)-primitive(lo))
    assert total>F(41,10000)
    print('exact rational certificate',total,'decimal',float(total))


def geometric():
    rng=Random(19304)
    for _ in range(500):
        pts=[(rng.random(),rng.random()) for _ in range(12)]
        tour=sum(dist(x,y) for x,y in zip(pts,pts[1:]+pts[:1]))
        second=sum(dist(x,y) for x,y in zip(pts,pts[2:]+pts[:2]))
        nearest=sum(sum(sorted(dist(p,q) for q in pts if q!=p)[:4]) for p in pts)
        assert 2*(tour+second)+1e-12>=nearest
    print('step-two geometric inequalities',500)


if __name__=='__main__':
    certified();geometric()
    for beta in (5/8,.6421,.712):
        a=approximate(beta,12000);b=approximate(beta,24000)
        assert abs(a-b)<2e-9
        print('beta',beta,'oriented floor',f'{b:.10f}')
