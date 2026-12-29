#!/usr/bin/env python3
"""Finite rational checks for one-point submodular bandits on matroids.

Run with Python 3.8 or later, without optimization. Sets are integer masks.
The scheduled tests integrate individual marginal gains by beta moments.
The Euclidean tests independently propagate polynomials coefficient by
coefficient. Both enumerate small reward tables for verification only.
"""

from collections import Counter, defaultdict
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations, combinations_with_replacement, permutations, product
from math import comb, factorial, gcd

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")

counts = Counter()
cache = lru_cache(maxsize=None)


def lcm(*denominators):
    """Common denominator, including on Python 3.8."""
    value = 1
    for d in denominators:
        value = value // gcd(value, d) * d
    return value


# Scheduled update and minimax bounds. Here each element is a one-bit mask.
def size(s):
    return bin(s).count("1")


def singletons(s):
    while s:
        j = s & -s
        yield j
        s -= j


def submasks(s):
    r = s
    while True:
        yield r
        if not r:
            break
        r = (r - 1) & s


def inc(j, s):
    return int(bool(j & s))


def legal(f):
    # All edges and two-dimensional faces of the Boolean cube.
    e = len(f) - 1
    return all(f[s | i] >= f[s] and
               all(f[s | i] + f[s | j] >= f[s] + f[s | i | j]
                   for j in singletons((e ^ s) ^ i))
               for s in range(e + 1) for i in singletons(e ^ s))


def matroids(n):
    e = (1 << n) - 1
    for k in range(1, n + 1):
        choices = [s for s in range(1, e + 1) if size(s) == k]
        for length in range(1, len(choices) + 1):
            for bases in combinations(choices, length):
                ind = {s for b in bases for s in submasks(b)}
                if all(i in ind for i in singletons(e)) and all(
                        any(a | i in ind for i in singletons(b & ~a))
                        for a in ind for b in ind if size(a) < size(b)):
                    yield bases, ind


@lru_cache(None)
def enumerated_matching(bases, a, b):
    # Independent small-instance oracle for the matching existence claim.
    for perm in permutations(singletons(b)):
        pairs = tuple(zip(singletons(a), perm))
        if all(((a ^ i) | j) in bases for i, j in pairs):
            assert all(i == j for i, j in pairs if a & j)
            return pairs
    raise AssertionError("no matching")


def matroid_check(e, bases, ind):
    counts["loopless matroids on up to 4 elements"] += 1
    k = size(bases[0])
    for a, b in product(bases, repeat=2):
        assert len(enumerated_matching(bases, a, b)) == k
    rank = {s: max(size(b & s) for b in bases) for s in submasks(e)}
    pstar = min(F(rank[s], size(s)) for s in rank if s)
    # For these small cases explicitly find an attaining distribution.
    witness = next(bs for bs in combinations_with_replacement(bases, pstar.denominator)
                   if min(sum(inc(i, b) for b in bs) for i in singletons(e))
                   >= pstar.numerator)
    assert min(F(sum(inc(i, b) for b in witness), len(witness))
               for i in singletons(e)) == pstar
    for order in permutations(singletons(e)):
        greedy = prefix = 0
        for i in order:
            prefix |= i
            if greedy | i in ind:
                greedy |= i
            assert size(greedy) == rank[prefix] >= size(prefix) * pstar
        assert greedy in bases
    return witness


@lru_cache(None)
def weight(n):
    h = F(1, 1024*n)
    m = 1
    while F(1, factorial(m+1)) > h:
        m += 1
    total = sum(F(1, factorial(i)) for i in range(m+1))
    w = tuple(1 / (total * factorial(i)) for i in range(m+1))
    assert sum(w) == 1 and w[0] >= F(1, 3)
    assert all(w[i] == (i+1)*w[i+1] for i in range(m))
    assert w[-1]/(m+1) <= h
    e_upper = total + F(1, m*factorial(m))
    assert sum(c/(i+1) for i, c in enumerate(w)) >= 1-1/e_upper
    return w


@lru_cache(None)
def moment(n, a, b):
    # Integral of w(s) s^a (1-s)^b. Check two independent evaluations.
    w = weight(n)
    value = sum(c * F(factorial(d+a)*factorial(b), factorial(d+a+b+1))
                for d, c in enumerate(w))
    assert value > 0
    assert value == sum(c*(-1)**i*comb(b, i)/(d+a+i+1)
                        for d, c in enumerate(w) for i in range(b+1))
    return value


def field_integrals(n, f, a, j):
    # Ordinary, w-weighted, and s*w-weighted integrals of the marginal.
    assert not a & j
    v = g = z = F(0)
    for r in submasks(a):
        gain = f[r | j] - f[r]
        l, b = size(r), size(a ^ r)
        assert 0 <= gain <= f[j]-f[0]
        v += gain * F(1, (l+b+1)*comb(l+b, l))
        g += gain * moment(n, l, b)
        z += gain * moment(n, l+1, b)
    assert 6*f[j]*z >= v*v
    return v, g, z


def base_integrals(n, f, a):
    # Integrals of w F_A and w (F_A-b)/s.
    w = weight(n)
    b = f[0]
    integral = potential = remainder = F(0)
    for r in submasks(a):
        l, z = size(r), size(a ^ r)
        integral += f[r] * moment(n, l, z)
        if r:
            potential += (f[r] - b) * moment(n, l-1, z)
        m = len(w)-1
        remainder += w[-1] * f[r] * F(factorial(m+l)*factorial(z),
                                        factorial(m+l+z+1))
    assert 0 <= potential <= sum(f[i] for i in singletons(a))
    assert 0 <= remainder <= f[a] * F(1, 1024*n)
    return integral, potential, remainder


def laws(n, bases, initial):
    e = (1 << n) - 1
    k = size(bases[0])
    x = {j: sum((p for a, p in initial.items() if a & j), F(0))
         for j in singletons(e)}
    assert sum(x.values()) == k and sum(initial.values()) == 1
    rows, transition = {}, {}
    for a in bases:
        Q = defaultdict(F)
        for b, mass in initial.items():
            for i, j in enumerated_matching(bases, a, b):
                Q[i, j] += mass
        for i in singletons(a):
            assert sum(Q[i, j] for j in singletons(e)) == 1
        trans = defaultdict(F)
        for j in singletons(e):
            assert sum(Q[i, j] for i in singletons(a)) == x[j]
            if x[j]:
                pi = {i: Q[i, j]/x[j] for i in singletons(a) if Q[i, j]}
            else:
                pi = {next(i for i in singletons(a) if ((a ^ i) | j) in bases): F(1)}
            assert sum(pi.values()) == 1
            rows[a, j] = pi
            for i, p in pi.items():
                assert ((a ^ i) | j) in bases
                if a & j:
                    assert i == j
                trans[(a ^ i) | j] += x[j]*p/k
        assert sum(trans.values()) == 1
        for j in singletons(e):
            assert sum(v*inc(j, b) for b, v in trans.items()) == (
                (k-1)*inc(j, a) + x[j])/k
        transition[a] = trans
    return x, rows, transition


def step(dist, trans):
    following = defaultdict(F)
    for a, mass in dist.items():
        for b, p in trans[a].items():
            if p:
                following[b] += mass*p
    return dict(following)


def probe_law(n, bases, ind, x, rows, dist):
    e, k = (1 << n)-1, size(bases[0])
    rho = moment(n, 0, 0)
    p = {j: (x[j] + F(k, n))/(2*k) for j in x}
    assert sum(p.values()) == 1 and min(p.values()) >= F(1, 2*n)
    assert sum(comb(k, l)*moment(n, l, k-l) for l in range(k+1)) == rho
    outcomes = defaultdict(F)
    for a, mass in dist.items():
        for j in singletons(e):
            for i, pi in rows[a, j].items():
                for r in submasks(a ^ i):
                    for marker, sign in product((0, 1), (-1, 1)):
                        l = size(r)+marker
                        pr = moment(n, l, k-l)/rho
                        played = (r | j) if sign > 0 else r
                        assert played in ind
                        signed = sign*(1-marker*inc(j, a))
                        outcomes[j, played, signed] += mass*p[j]*pi*pr/2
    assert sum(outcomes.values()) == 1
    for j in p:
        assert sum(v for (i, _, _), v in outcomes.items() if j == i) == p[j]
    return p, outcomes


def check_walk(n, bases, ind, initial, functions):
    k = size(bases[0])
    h = F(1, 1024*n)
    c = 1+h
    rho = moment(n, 0, 0)
    x, rows, trans = laws(n, bases, initial)
    # Short nonstationary walks use their exact telescoping endpoint.
    # At stationarity the same state law is valid for the full algorithmic L.
    stationary = step(initial, trans) == initial
    length = 1 if stationary else 5
    dist = defaultdict(F)
    law = initial
    for _ in range(length):
        for a, p0 in law.items():
            dist[a] += p0/length
        law = step(law, trans)
        for j in x:
            assert sum(v*inc(j, a) for a, v in law.items()) == x[j]
    assert sum(dist.values()) == 1
    p, outcomes = probe_law(n, bases, ind, x, rows, dist)
    for f in functions:
        counts["walk and reward cases"] += 1
        assert legal(f)
        b = f[0]
        W = sum(f[j] for j in x)
        B = sum(mass*f[a] for a, mass in dist.items())
        assert 0 <= b <= B <= W
        vals = {a: base_integrals(n, f, a) for a in bases}
        delta = F(k, length) * sum((law.get(a, 0)-initial.get(a, 0))*vals[a][1]
                                   for a in bases)
        M = sum(x[j]*(f[j]-b) for j in x)
        assert abs(delta) <= F(k, length)*M
        assert M <= min(W, k*(B-b))
        if stationary:
            assert delta == 0
        g = defaultdict(F)
        H = deriv = avg = F(0)
        for a, mass in dist.items():
            normal = deriv_a = F(0)
            for i in singletons(a):
                v, d, z = field_integrals(n, f, a ^ i, i)
                H += mass*x[i]*z
                normal += v
                deriv_a += d
            assert normal == f[a]-b
            assert deriv_a+vals[a][0] == f[a]-weight(n)[0]*b+vals[a][2]
            avg += mass*vals[a][0]
            deriv += mass*deriv_a
            for j in x:
                for i, pi in rows[a, j].items():
                    _, d, z = field_integrals(n, f, a ^ i, j)
                    g[j] += mass*pi*(d-inc(j, a)*z)
                    # Check the swap identity on k+1 points for degree at most k.
                    for l in range(k+1):
                        s = F(l, k)
                        def thin(t):
                            return sum(s**size(r)*(1-s)**size(t ^ r)*f[r]
                                       for r in submasks(t))
                        jump = sum(s**size(r)*(1-s)**size((a ^ i) ^ r) *
                                   (f[r | j]-f[r | i]) for r in submasks(a ^ i))
                        assert thin((a ^ i) | j)-thin(a) == s*jump
        xg = sum(x[j]*g[j] for j in x)
        assert xg == deriv + delta - H
        assert 6*W*H >= (B-b)**2
        assert 9*W*(H+weight(n)[0]*b) >= B*B
        assert H+weight(n)[0]*b >= 4*h*B-36*h*h*W
        # Average the update bit analytically for this first moment.
        G = defaultdict(F)
        Q = F(0)
        for (j, played, signed), prob in outcomes.items():
            Q += prob*f[played]
            G[j] += prob*f[played]*signed*2*c*rho/p[j]
        assert all(G[j] == c*g[j] for j in x)
        assert Q >= W/(4*n)
        # rho >= alpha. Use rho in every finite comparison as a stronger test.
        for o in bases:
            counts["base comparisons"] += 1
            ug = sum(g[j] for j in singletons(o))
            assert rho*f[o] <= avg+ug
            assert rho*f[o] <= (1+h)*B+ug-xg+delta-H-weight(n)[0]*b
            # For a short walk remove its exact endpoint before checking the
            # remaining budget, reserving the full long-walk error allowance.
            adjusted = rho*f[o]-delta+h*W/(64*n)
            assert adjusted <= (1-3*h)*B+ug-xg+h*W/(16*n)
            assert c*adjusted <= (1-2*h)*B+h*Q/2+c*(ug-xg)
            if not stationary:
                continue
            for q in (h, F(1, 2)):
                check_update_moments(n, k, x, dist, outcomes, p, f, o,
                                     B, Q, c*(ug-xg), q)


def check_update_moments(n, k, x, dist, outcomes, p, f, o, B, Q, pairing, q):
    counts["conditional moment checks"] += 1
    h = F(1, 1024*n)
    c, rho, d = 1+h, moment(n, 0, 0), q-h
    eta = q*q/(512*k*k)
    mean = (1-q)*(B+d)
    second = (1-q)*sum(pr*(f[a]+d)**2 for a, pr in dist.items())
    for (j, played, signed), pr in outcomes.items():
        y = f[played]
        coeff = 2*c*rho*signed/(q*p[j])
        ell = eta*coeff*(x[j]+F(k, n))
        assert abs(ell) <= F(1, 2) and ell*ell <= eta/8
        value0 = y+d
        value1 = value0+(inc(j, o)-x[j])*coeff-F(1, 4)
        assert max(abs(value0), abs(value1)) <= 10*n/h
        mean += q*pr*((1-y)*value0+y*value1)
        second += q*pr*((1-y)*value0**2+y*value1**2)
    assert mean == (1-q)*B+F(3, 4)*q*Q+pairing+d
    assert mean >= c*rho*f[o]+h*B+h*Q/4+d*(1-B)
    assert second <= 512*n*k/h*(B+f[o]+Q+d*(1-B))
    assert mean-h*h/(4096*n*k)*second >= (1+h/2)*rho*f[o]


def suite_walks():
    for n in range(1, 5):
        e = (1 << n)-1
        if n <= 3:
            # Exhaust all monotone submodular functions with these three levels.
            functions = [tuple(F(v, 2) for v in f)
                         for f in product(range(3), repeat=e+1) if legal(f)]
        else:
            functions = [tuple(F(bool(s & a)) for s in range(e+1))
                         for a in (1, 3, 7, 15)]
            functions += [tuple(F(min(2, size(s)), 2) for s in range(e+1))]
        for bases, ind in matroids(n):
            witness = matroid_check(e, bases, ind)
            for f in functions:
                pstar = min(F(sum(inc(j, a) for a in witness), len(witness))
                            for j in singletons(e))
                reward = sum(f[a] for a in witness)/len(witness)
                assert reward >= pstar*max(f[o] for o in bases)
            total = sum(range(1, len(bases)+1))
            initial = {a: F(i+1, total) for i, a in enumerate(bases)}
            check_walk(n, bases, ind, initial, functions)
            if len(bases) > 1:
                check_walk(n, bases, ind, {bases[-1]: F(1)}, functions[:2]+functions[-3:])


@lru_cache(None)
def log_interval(x):
    """Natural log enclosed by rational intervals using the atanh series."""
    assert x > 0
    if x < 1:
        lo, hi = log_interval(1/x)
        return -hi, -lo
    if x > 2:
        al, au = log_interval(F(2))
        bl, bu = log_interval(x/2)
        return al+bl, au+bu
    z = (x-1)/(x+1)
    partial = sum(2*z**(2*i+1)/(2*i+1) for i in range(16))
    return partial, partial + 2*z**33/(33*(1-z*z))


def divergence_bounds(u, x, a):
    lo = hi = F(0)
    for uj, xj in zip(u, x):
        ratio = (a+uj)/(a+xj)
        l, r = log_interval(ratio)
        lo += ratio-1-r
        hi += ratio-1-l
    return lo, hi


def suite_prox():
    # Rank one. Choose x so the initial Frank-Wolfe gap is just above tau.
    # Test an actual nonzero step, both mirror inequalities and the stopping rule.
    n, k = 2, 1
    a, h = F(1, 2), F(1, 2048)
    for q in (F(1, 2), F(1, 16), h):
        eta = q*q/512
        tau = eta/8
        xi = tau*a*a/2
        for sign in (1, -1):
            j = 0 if sign == 1 else 1
            initial = (F(1), F(0))
            def configuration(s, y):
                x = (1-s, s)
                p = (x[j]+a)/2
                gain = 2*(1+h)*moment(n, 0, 0)*sign/(q*p)
                grad = tuple(1/(a+x[i])-1/(a+y[i])-eta*gain*int(i == j)
                             for i in range(2))
                return x, gain, grad[0]-grad[1]
            left, right = F(0), F(1, 2)
            for _ in range(80):
                mid = (left+right)/2
                if configuration(mid, initial)[2] < 5*tau/4:
                    left = mid
                else:
                    right = mid
            x, gain, gap0 = configuration(right, initial)
            assert gap0 > tau
            y = (1-xi, xi)
            gap1 = configuration(right, y)[2]
            assert max(y[0]*gap1, -y[1]*gap1) <= tau
            d0, _ = divergence_bounds(initial, x, a)
            _, d1 = divergence_bounds(y, x, a)
            assert d0-d1-eta*gain*(initial[j]-y[j]) >= xi*tau/2
            ell = eta*gain*(x[j]+a)
            assert abs(ell) <= F(1, 2)
            assert -ell-log_interval(1-ell)[0] <= ell**2 <= eta/8
            for u in (initial, (F(0), F(1))):
                before = divergence_bounds(u, x, a)[0]
                after = divergence_bounds(u, y, a)[1]
                assert eta*gain*(u[j]-x[j]) <= before-after+eta/4
            counts["nontrivial rational prox steps"] += 1


def suite_parameters():
    for n in range(1, 33):
        h = F(1, 1024*n)
        assert F(5, 8) <= moment(n, 0, 0) <= 1
        for k in range(1, n+1):
            L = 64*k*n/h
            assert L.denominator == 1 and k/L + 36*h*h <= h/(16*n)
            A = n*k*k
            cutoff = int(A/h**3)
            times = sorted({1, A, 8*A, 8*A+1, 64*A, cutoff-1, cutoff, cutoff+1})
            prev = F(1)
            for t in times:
                q0 = F(1, 2)
                while q0**3*t > A:
                    q0 /= 2
                q = max(h, q0)
                assert h <= q <= prev and (q-h)**3*t <= A
                if t >= A:
                    assert 8*q**3*t >= A
                if t >= cutoff:
                    assert q == h
                assert h*h/(4096*n*k)*(10*n/h) <= 1
                prev = q
            if k < n:
                r = min(k, n-k)
                m = 1+(n-k)//r
                assert 0 <= n-k-r*(m-1) < r
                assert m >= 2 and r*r*m >= r*(n-k)
                for t in (1, 9, 2049, 10**9):
                    active = min(t, 1+r*r*m//2048)
                    assert 2048*active >= min(t, r*(n-k))
                    assert F(8*(active-1), r*r*m) <= F(1, 16)**2
            counts["dimension and schedule pairs"] += 1
    # Finite grid sampling and the total-variation error allowance.
    for probabilities in ([F(1, 3), F(1, 6), F(1, 2)],
                          [F(0), F(2, 11), F(9, 11)],
                          [F(1, 1024), F(1023, 1024)]):
        for grid in (4, 32, 256):
            cum = F(0)
            err = F(0)
            for p in probabilities:
                atoms = sum(cum <= F(i, grid) < cum+p for i in range(grid))
                err += abs(F(atoms, grid)-p)
                cum += p
            assert cum == 1 and err/2 <= F(len(probabilities), grid)


def suite_obstructions():
    # Boundary error in the rank-two four-element example.
    bases = (3, 5, 6, 9, 10, 12)
    initial = {3: F(1, 2), 12: F(1, 2)}
    x, _, trans = laws(4, bases, initial)
    assert set(x.values()) == {F(1, 2)}
    after = step(initial, trans)
    for t in range(10):
        s = F(t, 9)
        def hit(law):
            return sum(p*(1-(1-s)**size(a & 3)) for a, p in law.items())
        assert hit(after)-hit(initial) == s*s/4
    for n in range(1, 18):
        for k in range(1, n+1):
            H = F(k*k, n)*moment(n, 1, k-1)
            assert F(k, 3*n*(k+1)) <= H <= F(k, n*(k+1))
    assert F(2, 3)*(F(1, 2)+F(1, 8)) < F(1, 2)


def suite_lower():
    # Exact transcript trees. At each node compute the action from the history.
    # Compare each alternative against the same null for the designated group.
    for r, m in ((1, 2), (1, 3), (2, 2), (2, 3), (3, 2)):
        e = (1 << (r*m))-1
        groups = [tuple(1 << (g*m+i) for i in range(m)) for g in range(r)]
        for target in [e]+list(singletons(e))+[0]:
            assert legal(tuple(inc(target, s) for s in range(e+1)))
        hidden = [g[-1] for g in groups]
        def action(history):
            ans = 0
            for g in range(r):
                index = (len(history)+g+sum((1+i+g)*v for i, v in enumerate(history))) % (m+1)
                if index < m:
                    ans |= groups[g][index]
            return ans
        def mean(s, theta):
            return F(bool(s), 16)+F(7, 8*r)*sum(inc(j, s) for j in theta)
        assert mean(sum(hidden), hidden) == F(15, 16)
        for g in range(r):
            null = list(hidden)
            null[g] = 0
            acc = [F(0) for _ in range(6)]
            for label in groups[g]:
                theta = list(null)
                theta[g] = label
                tree = {(): (F(1), F(1))}
                expected_pulls = F(0)
                for depth in range(len(acc)):
                    counts["adaptive lower-bound transcript trees"] += 1
                    assert sum(v[0] for v in tree.values()) == 1
                    assert sum(v[1] for v in tree.values()) == 1
                    hit0 = hit1 = lo = hi = F(0)
                    nxt = {}
                    for hist, (w0, w1) in tree.items():
                        ll, uu = log_interval(w0/w1)
                        lo += w0*ll
                        hi += w0*uu
                        s = action(hist)
                        assert all(size(s & sum(group)) <= 1 for group in groups)
                        hit0 += w0*inc(label, s)
                        hit1 += w1*inc(label, s)
                        p, q = mean(s, null), mean(s, theta)
                        assert q-p == F(7, 8*r)*inc(label, s)
                        if q != p:
                            assert (q-p)**2/(q*(1-q)) <= F(16, r*r)
                        else:
                            assert inc(s, label) == 0
                        for value, a0, a1 in ((1, p, q), (0, 1-p, 1-q)):
                            if a0:
                                assert a1
                                nxt[hist+(value,)] = (w0*a0, w1*a1)
                    # KL is enclosed directly from transcript probabilities.
                    assert lo >= 2*(hit1-hit0)**2
                    assert hi <= 16*expected_pulls/(r*r)
                    expected_pulls += hit0
                    acc[depth] += hit1/m
                    tree = nxt
            for depth, prob in enumerate(acc):
                assert max(F(0), prob-F(1, m))**2 <= F(8*depth, r*r*m)
    assert F(5, 8)*F(15, 16)-F(1, 16)-F(7, 8)*(F(1, 2)+F(1, 16)) == F(1, 32)
    # A nontrivial prefix at the actual KL cutoff, with a large label set.
    r, m = 8, 256
    active = 1+r*r*m//2048
    assert active == 9
    assert F(8*(active-1), r*r*m) == F(1, 16)**2
    # Full active horizon, averaged over all 2^128 hidden vectors by symmetry.
    # Play the same label in each group. Keep it after a one and flip on a zero.
    r, m = 128, 2
    active = 1+r*r*m//2048
    averages = [F(0)]*active
    for zeros in range(r+1):
        mass = F(comb(r, zeros), 1 << r)
        mu0 = F(1, 16)+F(7*zeros, 8*r)
        mu1 = F(1, 16)+F(7*(r-zeros), 8*r)
        play0 = F(1)
        for t in range(active):
            averages[t] += mass*(play0*mu0+(1-play0)*mu1)
            play0 = play0*mu0+(1-play0)*(1-mu1)
    assert averages[0] == F(1, 2) and averages[1] > averages[0]
    assert all(v <= F(71, 128) for v in averages)
    assert active*F(75, 128)-sum(averages) >= F(active, 32)
    counts["rounds of the 256-element hidden-label replay"] = active


# Euclidean update. Here each element is a zero-based bit position.
@cache
def indices(mask):
    return tuple(i for i in range(mask.bit_length()) if mask & (1 << i))


@cache
def subsets(mask):
    return tuple(u for u in range(mask + 1) if u & mask == u)


def masks(n, k):
    return tuple(t for t in range(1 << n) if size(t) == k)


def vec(A, n):
    return tuple((A >> i) & 1 for i in range(n))


def dot(x, y):
    assert len(x) == len(y)
    return sum(a*b for a, b in zip(x, y))


def sub(x, y):
    return tuple(a-b for a, b in zip(x, y))


def norm2(x):
    return dot(x, x)


def is_matroid(independent):
    # The input is the downward closure of our proposed bases.
    return 0 in independent and all(any(I | (1 << j) in independent for j in indices(J & ~I))
                          for I in independent for J in independent if size(I) < size(J))


@cache
def down(bases):
    return frozenset(S for A in bases for S in subsets(A))


def families(n):
    # All nonempty equicardinal families, filtered by augmentation.
    for k in range(1, n+1):
        universe = masks(n, k)
        for r in range(1, len(universe)+1):
            for bases in combinations(universe, r):
                if is_matroid(down(bases)):
                    yield bases


def greedy(bases, w):
    A = 0
    for j in sorted(range(len(w)), key=lambda i: (-w[i], i)):
        if A | (1 << j) in down(bases):
            A |= 1 << j
    assert A in bases
    return A


@cache
def augmenting_matching(bases, A, B):
    # Map each column j of B to a row of A by augmenting paths.
    graph = {j: [i for i in indices(A) if ((A ^ (1 << i)) | (1 << j)) in bases]
             for j in indices(B)}
    for J in subsets(B):
        assert len({i for j in indices(J) for i in graph[j]}) >= size(J)
    owner = {}

    def augment(j, seen):
        for i in graph[j]:
            if i in seen:
                continue
            seen.add(i)
            if i not in owner or augment(owner[i], seen):
                owner[i] = j
                return True
        return False

    for j in indices(B):
        assert augment(j, set())
    inv = {j: i for i, j in owner.items()}
    assert set(inv) == set(indices(B)) and set(owner) == set(indices(A))
    assert all(inv[j] == j for j in indices(A & B))
    counts['exchange matchings'] += 1
    return inv


def matroid_tests():
    for n in range(1, 5):
        for bases in families(n):
            counts['labelled positive rank matroids'] += 1
            for A in bases:
                for B in bases:
                    augmenting_matching(bases, A, B)
            for w in product((-1, 0, 1), repeat=n):
                assert dot(vec(greedy(bases, w), n), w) == max(
                    dot(vec(A, n), w) for A in bases)
                counts['signed greedy checks'] += 1


# Polynomials represented by lists of coefficients in ascending degree.
def addto(p, q, scale=1, shift=0):
    if len(p) < len(q)+shift:
        p.extend([0]*(len(q)+shift-len(p)))
    for i, v in enumerate(q):
        if v:
            p[i+shift] += scale*v
    return p


def evalp(p, s):
    z = 0
    for v in reversed(p):
        z = z*s+v
    return z


def deriv(p):
    return [a*i for i, a in enumerate(p) if i]


def same(p, q):
    return not any(addto(list(p), q, -1))


@cache
def term(k, r):  # s^r (1-s)^(k-r)
    return (0,)*r + tuple((-1)**i*comb(k-r, i) for i in range(k-r+1))


def thin(A, f):
    out = []
    for S in subsets(A):
        addto(out, term(size(A), size(S)), f[S])
    return out


def diff_poly(A, j, f):
    assert not (A >> j) & 1
    out = []
    for S in subsets(A):
        addto(out, term(size(A), size(S)), f[S | (1 << j)]-f[S])
    return out


def integral(p, shift=0):
    return sum(F(c, i+shift+1) for i, c in enumerate(p))


@cache
def params(n, k):
    L = 1
    while factorial(L+1) < 192*n:
        L += 1
    a = [F(1, factorial(i)) for i in range(L+1)]
    w = [c/sum(a) for c in a]
    Z = integral(w)
    assert sum(w) == 1 and w[0] >= F(1, 3)
    assert same(addto(list(w), deriv(w), -1), [0]*L+[w[-1]])
    assert F(w[-1], L+1) <= F(1, 192*n)
    # e <= sum_{i=0}^L 1/i! + 1/(L L!) by a geometric tail.
    eup = sum(a)+F(1, L*factorial(L))
    assert 1-1/eup <= Z <= 1
    moment = tuple(integral(w, i) for i in range(k+3))
    P = []
    for r in range(k+1):
        pr = F(comb(k, r), Z*sum(a))*sum(
            F(factorial(r+i)*factorial(k-r), factorial(i)*factorial(k+i+1)) for i in range(L+1))
        by_expansion = comb(k, r)*dot(term(k, r), moment[:k+1])/Z
        assert pr == by_expansion and pr > 0
        P.append(pr)
    assert sum(P) == 1
    gamma, rho, B = F(1, 24*n), 1+F(1, 64*n), 50*n*n
    C = 2*n*rho*Z/gamma
    assert 0 < C <= B
    assert 1-gamma-rho*(1-F(7, 96*n)) >= F(1, 64*n)
    assert 1-rho/2 >= F(3, 8)
    theta = F(1, 16*B*B)
    assert 2*theta <= F(1, 64*n) and 3*theta*B*B <= F(1, 4)
    assert (B+2)*theta < 1 and B+2+theta*(B+2)**2 <= 2*B
    assert 2+2*(B+F(1, 8))**2 <= 3*B*B
    counts['rational kernels and constants'] += 1
    return w, Z, moment, P, gamma, rho, B, C, theta


def marg(law, n):
    return tuple(sum((p for A, p in law.items() if A & (1 << j)), F(0))
                 for j in range(n))


def walk(n, bases, nu):
    """Exact propagation by integer weights, checking every step or a fixed law."""
    assert sum(nu.values()) == 1 and set(nu) <= set(bases)
    assert is_matroid(down(bases)) and all(1 << j in down(bases) for j in range(n))
    k = size(bases[0])
    m = 192*n*k*k
    x = marg(nu, n)
    pi, matrix = {}, {}
    den = lcm(*(p.denominator for p in nu.values()))
    for A in bases:
        Qij = defaultdict(F)
        for B, p in nu.items():
            for j, i in augmenting_matching(bases, A, B).items():
                Qij[i, j] += p
        assert all(sum(q for (r, c), q in Qij.items() if r == i) == 1
                   for i in indices(A))
        edges = defaultdict(int)
        for j in range(n):
            col = {i: q for (i, c), q in Qij.items() if c == j}
            assert sum(col.values()) == x[j]
            if x[j]:
                pi[A, j] = {i: q/x[j] for i, q in col.items()}
            else:
                B = next(b for b in bases if (b >> j) & 1)
                pi[A, j] = {augmenting_matching(bases, A, B)[j]: F(1)}
                counts['zero column fallbacks'] += 1
            assert sum(pi[A, j].values()) == 1
            for i, p in pi[A, j].items():
                new = (A ^ (1 << i)) | (1 << j)
                assert new in bases and col.get(i, 0) == x[j]*p
                q = x[j]*p*den
                assert q.denominator == 1
                if q:
                    edges[new] += q.numerator
        assert sum(edges.values()) == k*den
        matrix[A] = edges
    dist = {A: int(p*den) for A, p in nu.items()}
    stepsum = defaultdict(int)
    base, d = k*den, den
    for step in range(m):
        new = defaultdict(int)
        for A, weight in dist.items():
            for B, c in matrix[A].items():
                new[B] += weight*c
        assert sum(new.values()) == d*base
        assert all(sum(a for A, a in new.items() if (A >> j) & 1) ==
                   d*base*x[j] for j in range(n))
        counts['walk transitions checked'] += 1
        if step == 0 and all(new.get(A, 0) == dist.get(A, 0)*base for A in bases):
            avg = end = nu
            break
        for A in bases:
            stepsum[A] = base*stepsum[A]+dist.get(A, 0)
        d *= base
        dist = new
    else:
        avg = {A: F(a*base, m*d) for A, a in stepsum.items() if a}
        end = {A: F(a, d) for A, a in dist.items() if a}
        counts['nonstationary walks'] += 1
    assert sum(avg.values()) == sum(end.values()) == 1
    assert marg(avg, n) == marg(end, n) == x
    return n, k, m, bases, nu, x, pi, avg, end


def is_ms(f):
    return (min(f) >= 0 and max(f) <= 1 and
            all(f[a] <= f[a | b] and f[a]+f[b] >= f[a | b]+f[a & b]
                for a in range(len(f)) for b in range(len(f))))


def comparison(data, f):
    n, k, m, bases, nu, x, pi, avg, end = data
    w, Z, moment, _, _, _, _, _, _ = params(n, k)
    assert is_ms(f)
    b = f[0]
    d = [f[1 << j]-b for j in range(n)]
    D, M = sum(d), dot(x, d)
    R = sum(q*f[A] for A, q in avg.items())
    assert M <= k*(R-b)
    # H here is the mean thinned reward polynomial. The integrated
    # diagonal term is named retained below.
    tables = {A: thin(A, f) for A in bases}
    H, delta = [], []
    h, v, a = ([[] for _ in x] for _ in range(3))
    for A in bases:
        addto(delta, tables[A], end.get(A, 0)-nu.get(A, 0))
    for A, prob in avg.items():
        addto(H, tables[A], prob)
        slopes = []
        for i in indices(A):
            di = diff_poly(A ^ (1 << i), i, f)
            addto(slopes, di)
            addto(a[i], di, prob)
        assert same(slopes, deriv(tables[A]))
        for j in range(n):
            for i, p in pi[A, j].items():
                T = A ^ (1 << i)
                Jij = diff_poly(T, j, f)
                jump = addto(list(tables[T | (1 << j)]), tables[A], -1)
                assert same(jump, [0]+addto(list(Jij), diff_poly(T, i, f), -1))
                addto(h[j], Jij, prob*p)
                addto(v[j], Jij, prob*p)
                if (A >> j) & 1:
                    addto(v[j], Jij, -prob*p, 1)
    assert H[0] == b and sum(H) == R and delta[0] == 0
    hp, rhs = [], []
    for j in range(n):
        addto(hp, a[j])
        addto(rhs, h[j], x[j])
        assert same(addto(list(h[j]), a[j], -1, 1), v[j])
    assert same(hp, deriv(H))
    assert same(addto(rhs, delta[1:], -F(k, m)), hp)
    lam = F(1, 4*n)

    def weight(poly, shift=0):
        return dot(poly, moment[shift:shift+len(poly)])

    g = [weight(u) for u in v]
    for j in range(n):
        assert integral(a[j], 1)*x[j] >= lam*integral(a[j])-lam**2*d[j]/2
    retained = sum(x[j]*weight(a[j], 1) for j in range(n))
    assert retained >= (R-b)*F(1, 12*n)-D*F(1, 96*n*n)
    assert 9*(D+n*b)*(retained+w[0]*b) >= R*R
    assert dot(x, g) == weight(hp)+F(k, m)*weight(delta[1:])-retained
    lhs = weight(H)+weight(hp)
    assert lhs == R-w[0]*b+w[-1]*integral(H, len(w)-1)
    assert lhs <= R-w[0]*b+R*F(1, 192*n)
    for s in [F(0), F(1, 5), F(1, 2), F(2, 3), F(1)]:
        assert abs(evalp(delta, s)) <= s*M
        assert all(0 <= evalp(a[j], s) <= x[j]*d[j] for j in range(n))
        for O in bases:
            assert f[O] <= evalp(H, s)+sum(evalp(v[j], s) for j in indices(O))
    for O in bases:
        lin = dot(sub(vec(O, n), x), g)
        assert Z*f[O] <= weight(H)+sum(g[j] for j in indices(O))
        assert lhs >= Z*f[O]-lin+retained-Z*R/(192*n)
        # Check the stronger rational target Z rather than evaluating e.
        assert Z*f[O] <= (1-F(7, 96*n))*R+D*F(1, 96*n*n)+lin
        counts['integrated comparisons'] += 1
    return R, D, g


def outcomes(data, f):
    """Enumerate actions first. A uniform subset given its size has known mass."""
    n, k, _, bases, _, _, pi, avg, _ = data
    _, _, _, P, gamma, _, _, _, _ = params(n, k)
    # Keys record branch, signed update (+/-(column+1) or 0), exact reward.
    events = defaultdict(F)
    for A, q in avg.items():
        events[False, 0, f[A]] += q*(1-gamma)
        for j in range(n):
            for i, p in pi[A, j].items():
                for U in subsets(A):
                    r = size(U)
                    mass = q*p*gamma*P[r]/(2*n*comb(k, r))
                    V = U & ~(1 << i)
                    for sign, S in ((1, V | (1 << j)), (-1, V)):
                        assert S in down(bases)
                        if sign == 1:
                            assert f[S] >= f[1 << j]
                        key = 0 if ((U >> j) & 1) else sign*(j+1)
                        events[True, key, f[S]] += mass
                        counts['feasible signed branches'] += 1
    assert sum(events.values()) == 1
    assert sum(mass for (ex, _, _), mass in events.items() if ex) == gamma
    return events


def residual(key, y, diff, C):
    """Euclidean residual with a signed one-based column or zero."""
    if not key:
        return -y
    return -y-(C if key > 0 else -C)*diff[abs(key)-1]+F(1, 8)


def experiment(data, f, cert, noisy):
    n, k, _, bases, _, x, _, _, _ = data
    R, D, g = cert
    _, Z, _, _, gamma, rho, B, C, theta = params(n, k)
    # Local notation: R is base reward, W is unconditional probe reward,
    # Z is the kernel integral, and rho is the factor multiplier.
    # Exact observation, then reward coin, or endpoint noise of the same mean.
    law = defaultdict(F)
    W = F(0)
    for (ex, key, r), mass in outcomes(data, f).items():
        for y, q in ([(F(0), 1-r), (F(1), r)] if noisy else [(r, F(1))]):
            if ex:
                W += q*mass*y
            if key and y:
                law[key, y] += q*mass*y
            law[0, y] += q*mass*(1-y if key else 1)
    assert sum(law.values()) == 1
    EY = sum(m*y for (_, y), m in law.items())
    assert EY == (1-gamma)*R+W and W >= D*F(1, 48*n*n)
    means = [F(0)]*n
    trigger = F(0)
    for (key, y), mass in law.items():
        if key:
            trigger += mass
            means[abs(key)-1] += (C if key > 0 else -C)*mass
    assert trigger <= W and means == [rho*z for z in g]
    for O in bases:
        diff = sub(vec(O, n), x)
        # Direct moments of L, without using the inserted marginal formula.
        EL = EL2 = F(0)
        for (key, y), mass in law.items():
            ell = residual(key, y, diff, C)
            assert abs(ell) <= B+2
            EL += mass*ell
            EL2 += mass*ell*ell
        assert EL == -dot(diff, means)+trigger/8-EY
        assert rho*Z*f[O]+EL-trigger/8 <= -R/(64*n)-3*W/8
        assert EL2 <= 2*R+3*B*B*W
        assert rho*Z*f[O]+EL+theta*EL2 <= 0
        counts['noisy moment bounds' if noisy else 'exact moment bounds'] += 1


def objectives(n):
    for vals in product((0, 1, 2), repeat=1 << n):
        if all(vals[a] <= vals[a | b] and
               vals[a]+vals[b] >= vals[a | b]+vals[a & b]
               for a in range(1 << n) for b in range(1 << n)):
            yield tuple(F(i, 2) for i in vals)


def check_euclidean(data, f, noisy=True):
    cert = comparison(data, f)
    experiment(data, f, cert, False)
    if noisy:
        experiment(data, f, cert, True)


def euclidean_rounds():
    for n in range(1, 4):
        fs = list(objectives(n))
        if n == 3:
            assert len(fs) == 46
        for bases in families(n):
            if any(1 << j not in down(bases) for j in range(n)):
                continue
            nu = {B: F(i+1, sum(range(1, len(bases)+1)))
                  for i, B in enumerate(bases)}
            for law in ([nu, {bases[-1]: F(1)}] if len(bases) > 1 else [nu]):
                data = walk(n, bases, law)
                for f in fs:
                    check_euclidean(data, f)
    # Four-element examples with changing base laws, including a partition
    # matroid. Elements 0,1 form one group in the partition example.
    for bases, nu in [(masks(4, 2), {3: F(1, 2), 12: F(1, 2)}),
                      ((5, 6, 9, 10), {5: F(2, 3), 10: F(1, 3)})]:
        data = walk(4, bases, nu)
        assert data[-2] != nu
        for mask in (3, 5, 9):
            check_euclidean(data, [F(int(bool(s & mask))) for s in range(16)])
    # A graphic matroid, with the forest rank of a different graph as reward.
    def rank(edges, S):
        blocks = list(range(4))
        for j in indices(S):
            a, b = edges[j]
            x, y = blocks[a], blocks[b]
            blocks = [x if v == y else v for v in blocks]
        return 4-len(set(blocks))

    edges = list(combinations(range(4), 2))
    bases = tuple(A for A in masks(6, 3) if rank(edges, A) == 3)
    assert len(bases) == 16
    rotated = edges[1:]+edges[:1]
    f = [F(rank(rotated, s), 3) for s in range(64)]
    # Include a zero column, a fractional pair and common tree elements.
    data = walk(6, bases, {bases[0]: F(3, 5), bases[1]: F(2, 5)})
    check_euclidean(data, f)
    assert counts['zero column fallbacks'] > 0 and counts['nonstationary walks'] >= 2


def projection(bases, y, eps, limit):
    # Frank-Wolfe with exact integer numerators. Vertex v_l contributes
    # weight 3*l*(l+1) to z_r's denominator (r-1)*r*(r+1).
    n = len(y)
    den = lcm(*(a.denominator for a in y))
    target = [int(a*den) for a in y]
    weights = list(vec(bases[0], n))
    scale = 1
    support = Counter({bases[0]: 1})
    for r in range(1, limit+1):
        costs = [a*scale-w*den for a, w in zip(target, weights)]
        v = greedy(bases, costs)
        gap = scale*sum(costs[j] for j in indices(v))-dot(costs, weights)
        assert gap >= 0
        if gap*eps.denominator <= eps.numerator*scale*scale*den:
            z = tuple(F(w, scale) for w in weights)
            assert max(dot(sub(y, z), sub(vec(A, n), z)) for A in bases) <= eps
            assert marg({A: F(c, scale) for A, c in support.items()}, n) == z
            counts['FW iterations'] += r
            return z
        if r == 1:
            support.clear()
            weights = [0]*n
            scale = 0
        c = 3*r*(r+1)
        support[v] += c
        for j in indices(v):
            weights[j] += c
        scale += c
        assert scale == r*(r+1)*(r+2)
    raise AssertionError("FW gap certificate missed")


def update_tests():
    # Exercise the production parameters in rank one, both signs, and use
    # smaller B,C for many higher-rank tests of the identical projection lemma.
    for n, k, B, C in [(2, 1, *params(2, 1)[6:8]), (3, 1, 4, F(3)),
                       (4, 2, 4, F(7, 2)), (4, 3, 5, F(4))]:
        bases = masks(n, k)
        eta, eps = F(1, 8*B*B), F(1, 128*B*B)
        limit = 34*k*eps.denominator
        points = [vec(bases[0], n)]
        if n > 2:
            points.append(tuple(F(k, n) for _ in range(n)))
        for x in points:
            for j, sign in product(range(n), (-1, 1)):
                hat = tuple(sign*C*(i == j) for i in range(n))
                y = tuple(x[i]+eta*hat[i] for i in range(n))
                z = projection(bases, y, eps, limit)
                for A in bases:
                    u = vec(A, n)
                    diff = (norm2(sub(u, x))-norm2(sub(u, z)))/(2*eta)
                    assert dot(sub(u, x), hat)-F(1, 8) <= diff
                    for Y in (F(0), F(1, 7), F(1)):
                        # Same residual as in the likelihood enumeration.
                        L = residual(sign*(j+1), Y, sub(u, x), C)
                        assert L+dot(sub(u, x), hat)-F(1, 8) == -Y
                        assert -Y <= L+diff
                        assert residual(0, Y, sub(u, x), C) == -Y
                        counts['pathwise cancellations'] += 1
                    counts['projection energy inequalities'] += 1


def rounding_tests():
    for n, k in [(2, 1), (4, 2), (8, 7)]:
        _, _, _, P, _, _, B, _, _ = params(n, k)
        for t in (1, 3, 1024, 10**30):
            N = 34*k*128*B**2
            H = 2*192*n*k*k+k+12
            K = N+n+2
            xi = F(1, 8*B*(t+1)**2)
            grid = 1 << (H*K*xi.denominator-1).bit_length()
            assert F(H*K, grid) <= xi and 4*B*xi <= F(1, (t+1)**2)
            prev, cum, err = 0, F(0), F(0)
            for p in P:
                cum += p
                boundary = -((-cum*grid)//1)
                err += abs(p-F(boundary-prev, grid))
                prev = boundary
            assert prev == grid and err/2 <= K*F(1, grid)
            counts['dyadic budgets'] += 1


def obstruction_tests():
    f0 = tuple(F(size(S), 2) for S in range(4))
    f1 = tuple(F(int(S > 0), 2) for S in range(4))
    assert is_ms(f0) and is_ms(f1) and f0[:3] == f1[:3]

    def value_and_slope(f, x, y):
        value = (1-x)*(1-y)*f[0]+x*(1-y)*f[1]+(1-x)*y*f[2]+x*y*f[3]
        dx = (1-y)*(f[1]-f[0])+y*(f[3]-f[2])
        dy = (1-x)*(f[2]-f[0])+x*(f[3]-f[1])
        return value, dx-dy

    args = (F(1, 3), F(2, 3))
    assert sub(value_and_slope(f0, *args),
               value_and_slope(f1, *args)) == (F(1, 9), F(1, 6))
    g0 = (0, 0, 1, 1)
    g1 = (0, 1, 1, 1)
    assert is_ms(g0) and is_ms(g1)
    assert [i for i in range(3) if g0[i] != g1[i]] == [1]
    for d in range(2, 40):
        p = F(1, d)
        moments = []
        for f in (g0, g1):
            mid = F(1, 2)
            hit = mid+(f[1]-mid)/p
            assert p*hit+(1-p)*mid == f[1]
            sec = p*hit*hit+(1-p)*mid*mid
            assert sec-f[1]**2 == (1-p)/(4*p)
            moments.append(sec)
        assert max(moments) >= 1/(4*p)
        # Rank one, d_1=1, x_1=p and a_1(s)=p.
        assert p*integral([p], 1) == p*p/2 == p*integral([p])-p*p/2
        counts['rare observation and overlap controls'] += 1
    # 12 and 34 with matching 1 <-> 4, 2 <-> 3. Count all eight outcomes.
    frequencies = Counter()
    for A, B in product((3, 12), repeat=2):
        for i in indices(A):
            j = i if A == B else 3-i
            frequencies[(A ^ (1 << i)) | (1 << j)] += 1
    law = {A: F(c, 8) for A, c in frequencies.items()}
    assert marg(law, 4) == (F(1, 2),)*4
    assert law[3]+law[12] == F(1, 2)
    for target, before in ((3, F(1, 2)), (5, F(1))):
        assert F(sum(bool(A & target) for A in (3, 12)), 2) == before
        assert sum(p for A, p in law.items() if A & target) == F(3, 4)


def lower_bound_tests():
    # Every possible all-zero path on the indicated small games, shorter
    # independent actions included. Repeating the first successful play
    # realizes the largest possible reward after the first hit.
    for n in range(2, 9):
        for k in range(1, n//2+1):
            actions = [s for s in range(1 << n) if size(s) <= k]
            for h in range(1, n//(2*k)+1):
                best = 0
                for path in product(actions, repeat=h):
                    seen = total = 0
                    for t, S in enumerate(path, 1):
                        seen |= S
                        assert size(seen) <= k*t
                        total += size(seen)
                    best = max(best, total)
                    counts['zero-feedback paths'] += 1
                assert F(best, n) == F(k*h*(h+1), 2*n)
                assert 2*best <= h*n
    for n in range(2, 50):
        for k in range(1, n//2+1):
            for T in (1, 2, n//(2*k), n//(2*k)+1, 3*n):
                h = min(T, n//(2*k))
                assert 4*h >= min(T, F(n, k)) and k*(h+1) <= n
                counts['lower bound integer budgets'] += 1


def main():
    suite_parameters()
    suite_walks()
    suite_prox()
    suite_obstructions()
    suite_lower()
    matroid_tests()
    for n in (1, 2, 3, 4, 5, 8, 13, 32, 100):
        for k in sorted({1, max(1, n//2), n}):
            params(n, k)
    euclidean_rounds()
    update_tests()
    rounding_tests()
    obstruction_tests()
    lower_bound_tests()
    for label, total in counts.items():
        print(f"{total:7d}  {label}")
    print("PASS  All finite checks used integer or rational arithmetic.")


if __name__ == "__main__":
    main()
