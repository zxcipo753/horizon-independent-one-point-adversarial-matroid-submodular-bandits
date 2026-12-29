#!/usr/bin/env python3
"""Finite rational checks for one-point submodular bandits on matroids.

Run with Python 3.8 or later, without optimization. The monotone
checks represent sets by integer masks.
The scheduled tests integrate individual marginal gains by beta moments.
The Euclidean tests independently propagate polynomials coefficient by
coefficient. The non-monotone checks use frozensets, a rational schedule
certificate, two scalar inclusion profiles, a full rank-two directed cut
and exact enumeration on short grids. All reward tables are for testing.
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


def monotone_checks():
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


# Non-monotone rewards. Sets here are frozensets of zero-based indices.
stats = Counter()
zero, one = F(0), F(1)
empty = frozenset()
sgrid = [F(i, 10000) for i in
         (3800, 3786, 3761, 3725, 3674, 3605, 3515, 3398, 3250, 3062, 3000)]
cs = [one] + [F(i, 100) for i in (29, 42, 52, 61, 68, 75, 80, 85, 89, 92)]
gamma, beta, q = F(4021, 10000), F(201, 500), F(1, 16384)


def mass():
    return defaultdict(F)


def add_scaled(out, dist, scale=one):
    for key, p in dist.items():
        if p and scale:
            out[key] += scale*p


def unit(dist):
    assert all(p >= 0 for p in dist.values())
    assert sum(dist.values()) == 1


def poly(z, order):
    return sum((z**i / factorial(i) for i in range(order+1)), zero)


def lo(a):
    assert 0 <= a <= 1
    return poly(-a, 15)


def hi(a):
    return lo(a) + a**16/factorial(16)


def omission_series(a, v):
    return lo(a)*sum(a**(i+1)*v**i/factorial(i+1) for i in range(16))


def restriction_price(c, g):
    a = c/(2+c)
    b = 2/(2+c)
    price = b*(1+c+g/c)
    assert a+b == 1 and 2*a == c*b
    return a, b, price


def schedule():
    cert = (503590, 503617, 503603, 503617, 503615, 503605,
            503609, 503597, 503609, 503606, 506649)
    ell = (lo(1-sgrid[-1])-hi(one))/3
    zupper = 1+F(3, 2)*(hi(1-sgrid[-1])-lo(one))
    assert restriction_price(one, F(1, 4)) == (F(1, 3), F(2, 3), F(3, 2))
    for r, s in enumerate(sgrid):
        assert (s*10**6).denominator == 1 and s > F(1, 10**6)
        v = F(r, 30)
        slope = 2*lo(one)+ell-(3-s*s)/2*hi(1-s)
        assert slope > F(105, 10000)
        lower = v*(omission_series(one, v)+ell)
        lower += (1-v)*(lo(1-s)-hi(one)+omission_series(1-s, v))
        assert 10**6*lower >= cert[r] >= 503590
        if r:
            assert sgrid[r-1] > s and v < F(1, 2)
            a, b, price = restriction_price(cs[r], v*(1-v))
            assert price <= 2
            zupper += price*(hi(1-sgrid[r-1])-lo(1-s))
        stats["schedule pieces"] += 1
    assert zupper <= F(1252332, 10**6)
    # For every k>=1, 1/m<=rho, k/m=k/L=rho.
    rho = F(1, 10**6)
    wt_error = rho + 2*rho
    assert 1-hi(one)-wt_error > F(3, 5)
    theta = min(cert)*rho - 2*rho - F(4, 3)*wt_error
    z = zupper + 2*wt_error + rho
    assert theta > F("0.50358") and z < F("1.25234")
    assert F("0.50358") > gamma*F("1.25234")
    assert (1-3*q)*gamma - q/4 > beta > hi(one)
    a = F("0.40131")
    peak = 1-3*a/2
    tail = F(18, 17*factorial(17))
    assert poly(peak, 16)+tail < F("1.488897")
    assert 1+a*(poly(one, 16)-F(3, 2)) > F("1.488908")
    for c in cs:
        assert restriction_price(c, F(1, 4))[2]-F(3, 2) == (c-1)**2/(2*c*(2+c))
    print("Certified 11 interval bounds and the production constants")
    print("  omitted mass > 50358/100000, action mass < 125234/100000")
    print("  comparison >= 4021/10000, anytime discount = 201/500")


def scalar_profiles():
    """Independent integer enclosure for the actual k=1 grid.

    Use the forward recurrence rather than Taylor approximations or continuous
    time. Ceil all costs and inclusions, floor all omitted masses. In addition
    to x=1 test x=7/10, for which both delay cases have positive probability.
    """
    m = 10**6
    scale = 300*10**16*m
    step = scale//m
    assert step % 300 == 0
    intervals = [(int(m*sgrid[10]), F(3, 2)+F(1, 3*m))]
    for r in range(10, 0, -1):
        d = F(r, 30)
        a, _, cost = restriction_price(cs[r], d*(1-d))
        intervals.append((int(m*sgrid[r-1]), cost+a/m))
    intervals.append((m, zero))
    c_hi = r1_hi = r7_hi = o1_lo = o7_lo = 0
    prev = 1
    for end, cost in intervals:
        cost_step = -((-step*cost.numerator)//cost.denominator)
        # v=3/10 gives s_8. Columns absent from X start immediately.
        r7_step = step*(70 if end > m*sgrid[8] else 21)//100
        bonus = step//10 if end <= m*sgrid[10] else 0
        r1_step = step if end > m*sgrid[0] else 0
        for i in range(prev+1, end+1):
            denom = (i-1)*m
            num = denom-i
            c_hi = (num*c_hi+denom-1)//denom+cost_step
            o1_lo = (num*o1_lo-i*r1_hi)//denom+step
            o7_lo = (num*o7_lo-i*r7_hi)//denom+step+bonus
            r1_hi = (num*r1_hi+denom-1)//denom+r1_step
            r7_hi = ((10*denom-7*i)*r7_hi+10*denom-1)//(10*denom)+r7_step
        prev = end
    assert prev == m
    assert F(c_hi+scale, scale) < F("1.25234")
    assert F(min(o1_lo, o7_lo), scale) > F("0.50358")
    assert F(min(o1_lo, o7_lo), c_hi+scale) > gamma
    stats["rank-one grid steps, two scalar profiles"] += m-1


@lru_cache(None)
def power(A):
    return tuple(frozenset(s) for i in range(len(A)+1)
                 for s in combinations(sorted(A), i))


def greedy_set(E, ind, w):
    A = empty
    for j in sorted(E, key=lambda j: (w[j], j)):
        if A | {j} in ind:
            A = A | {j}
    return A


def exchange(A, B, bases):
    """Augmenting paths with one-direction feasibility."""
    assert A in bases and B in bases
    owner = {}

    def augment(j, seen):
        for i in sorted(A):
            if i in seen or (A-{i}) | {j} not in bases:
                continue
            seen.add(i)
            if i not in owner or augment(owner[i], seen):
                owner[i] = j
                return True
        return False

    for j in sorted(B):
        assert augment(j, set())
    mapping = {j: i for i, j in owner.items()}
    assert set(mapping) == B and set(mapping.values()) == A
    assert all((A-{i}) | {j} in bases for j, i in mapping.items())
    assert all(mapping[j] == j for j in A & B)
    stats["matchings"] += 1
    return mapping


def audit_bases(E, bases):
    ind = {D for A in bases for D in power(A)}
    for S in ind:
        for T in ind:
            if len(S) < len(T):
                assert any(S | {i} in ind for i in T-S)
    for A in bases:
        for B in bases:
            exchange(A, B, bases)
    for w in product((-1, 0, 1), repeat=len(E)):
        opt = greedy_set(E, ind, w)
        assert opt in bases
        assert sum(w[j] for j in opt) == min(sum(w[j] for j in A) for A in bases)
        stats["signed greedy"] += 1


def enumerate_base_families():
    for n in range(1, 5):
        E = frozenset(range(n))
        for k in range(1, n+1):
            sets = frozenset(A for A in power(E) if len(A) == k)
            for b in power(sets):
                if b and all(any((A-{j}) | {i} in b for i in B-A)
                             for A in b for B in b for j in A-B):
                    audit_bases(E, b)
                    stats["labelled positive-rank matroids <=4"] += 1
    assert stats["labelled positive-rank matroids <=4"] == 87
    # A graphic and a nonrepresentable example.
    E = frozenset(range(6))
    col = (1, 2, 4, 3, 5, 6)
    graphic = {frozenset((a, b, c)) for a, b, c in combinations(E, 3)
               if col[a] ^ col[b] ^ col[c]}
    assert len(graphic) == 16
    audit_bases(E, graphic)
    E = frozenset(range(8))
    excluded = {frozenset((2*a, 2*a+1, 2*b, 2*b+1))
                for a, b in combinations(range(4), 2) if (a, b) != (2, 3)}
    vamos = {A for A in power(E) if len(A) == 4 and A not in excluded}
    assert len(vamos) == 65
    audit_bases(E, vamos)


def submod(E, f):
    return all(f[S | {i}]+f[S | {j}] >= f[S]+f[S | {i, j}]
               for S in power(E) for i, j in combinations(E-S, 2))


def branches(A, probs):
    """Full product law. probs is the inclusion probability by element."""
    law = mass()
    for S in power(A):
        p = one
        for j in A:
            p *= probs[j] if j in S else 1-probs[j]
        if p:
            law[S] += p
    unit(law)
    return law


@lru_cache(None)
def thinning_law(A, t):
    return branches(A, {j: t for j in A})


def mean(dist, f):
    return sum((p*f[S] for S, p in dist.items()), zero)


def fair_support(E, f):
    # This independently checks the uniform control on every subset of W.
    for W in power(E):
        h = mean(thinning_law(W, F(1, 2)), f)
        assert 4*h >= max(f[U] for U in power(W))
        stats["fair subset"] += 1


def add_atom(law, j, W, S, gate, weight):
    assert S <= W-{j} and 0 <= gate <= 1
    if weight*gate:
        law[j, W, S, 1] += weight*gate
    if weight*(1-gate):
        law[j, W, S, 0] += weight*(1-gate)


def deletion(E, D, W, x, c):
    """The type is implicit. Every requested column has unit mass."""
    p = {j: (1-x[j])/(c+1-x[j]) for j in D}
    order = sorted(D, key=lambda j: (x[j]*(1-x[j]), j))
    action = branches(D, {j: 1-p[j] for j in D})
    field = mass()
    prev = empty
    for j in order:
        # Addition sets at the two outer deletion chains.
        for kept, weight in branches(prev, {i: 1-p[i] for i in prev}).items():
            add_atom(field, j, W, kept | (D-prev-{j}), one, (1-p[j])*weight)
            add_atom(field, j, W, kept, one, p[j]*weight)
        prev = prev | {j}
    for j in E-D:
        add_atom(field, j, W, empty, zero, one)
    return action, field


def integrate(E, field, f):
    out = dict.fromkeys(E, zero)
    for (j, W, S, a), p in field.items():
        out[j] += p*a*(f[S | {j}]-f[S])
    return out


def pair(O, x, v):
    return sum((v[j]*(int(j in O)-x[j]) for j in x), zero)


def small_tables():
    E = frozenset(range(3))
    sets = power(E)
    weights = [
        ((one, F(9, 10), F(4, 5)), F(3, 4)),
        ((zero, F(1, 2), one), one),
        ((F(4, 9), F(17, 18), F(1, 5)), F(21, 50)),
    ]
    cases = []
    for data, c in weights:
        x = dict(enumerate(data))
        g = max(z*(1-z) for z in x.values())
        action, law = deletion(E, E, E, x, c)
        cases.append((x, g, c, action, law))
    for values in product((zero, F(1, 2), one), repeat=len(sets)):
        f = dict(zip(sets, values))
        if not submod(E, f):
            continue
        stats["ternary submodular tables"] += 1
        fair_support(E, f)
        for x, g, c, action, law in cases:
            v = integrate(E, law, f)
            val = mean(action, f)
            for O in sets:
                assert f[O]+c*f[E] <= (1+c+g/c)*val+pair(O, x, v)
                stats["deletion inequalities"] += 1
    assert stats["ternary submodular tables"] == 635
    assert stats["deletion inequalities"] == 15240


class Experiment:
    """An enumerated padded matroid, its walk and conditional column laws."""
    def __init__(self, groups, k, items, weights):
        self.real = frozenset().union(*groups)
        n = len(self.real)
        assert self.real == frozenset(range(n))
        self.E = E = frozenset(range(n+k))
        self.k = k
        self.dummy = E-self.real
        self.ind = {A for A in power(E) if len(A) <= k
                    and all(len(A & g) <= 1 for g in groups)}
        self.bases = bases = {A for A in self.ind if len(A) == k}
        self.comps = tuple(S | frozenset(range(n, n+k-len(S)))
                           for S in power(self.real) if S in self.ind)
        assert all(O in bases for O in self.comps)
        self.nu = {frozenset(item): p for item, p in zip(items, weights)}
        unit(self.nu)
        assert set(self.nu) <= bases
        self.x = x = {j: sum((p for B, p in self.nu.items() if j in B), zero)
                      for j in E}
        assert sum(x.values()) == k
        self.matrix, self.pi = {}, {}
        for A in bases:
            Q = mass()
            for B, p in self.nu.items():
                for j, i in exchange(A, B, bases).items():
                    Q[i, j] += p
            self.matrix[A] = Q
            assert all(sum(p for (l, _), p in Q.items() if l == i) == 1 for i in A)
            for j in E:
                assert sum(p for (_, t), p in Q.items() if t == j) == x[j]
                if x[j]:
                    pi = {i: p/x[j] for (i, l), p in Q.items() if l == j}
                else:
                    pi = {next(i for i in sorted(A) if (A-{i}) | {j} in bases): one}
                    stats["zero column fallback"] += 1
                unit(pi)
                assert all((A-{i}) | {j} in bases for i in pi)
                assert j not in A or pi == {j: one}
                self.pi[A, j] = pi

    def first_walk(self, length):
        avg = mass()
        current = self.nu
        for step in range(length):
            add_scaled(avg, current, F(1, length))
            nxt = mass()
            for A, p in current.items():
                for (i, j), a in self.matrix[A].items():
                    nxt[(A-{i}) | {j}] += p*a/self.k
            unit(nxt)
            assert all(sum(p for A, p in nxt.items() if j in A) == z
                       for j, z in self.x.items())
            if nxt != current:
                stats["nonstationary steps"] += 1
            current = nxt
        unit(avg)
        self.X, self.end, self.length = avg, current, length

    def functions(self):
        E, real = self.E, self.real
        examples = [
            lambda S: zero,
            lambda S: F(2, 3),
            lambda S: F(int(0 not in S)),
            lambda S: F(int(bool(S))),
            lambda S: F(int(0 in S and 1 not in S)),
            lambda S: F(int(1 in S and 0 not in S)),
            lambda S: F(int(max(real) in S)),
            lambda S: F(len(S)*(len(real)-len(S)), len(real)**2),
            lambda S: F(1+sum((i+1)*int(i in S and (i+1) % len(real) not in S)
                              for i in real), 1+sum(i+1 for i in real)),
        ]
        for fun in examples:
            f = {A: fun(A & real) for A in power(E)}
            assert min(f.values()) >= 0 and max(f.values()) <= 1
            assert submod(E, f)
            yield f

    def aux(self, H, c, g, fs):
        assert all(self.x[j]*(1-self.x[j]) <= g for j in H)
        a, b, price = restriction_price(c, g)
        Wfield, Hfield, cut, end, keep = (mass() for _ in range(5))
        for X, p in self.X.items():
            D = X & H
            cut[D] += p
            for j in self.E:
                if j in H:
                    for row, z in self.pi[X, j].items():
                        add_atom(Wfield, j, X, D-{row}, one, p*z)
                else:
                    add_atom(Wfield, j, X, empty, zero, p)
            action, field = deletion(self.E, D, X, self.x, c)
            add_scaled(Hfield, field, p)
            add_scaled(keep, action, p)
        for A, p in self.end.items():
            end[A & H] += p
        unit(keep)
        unit(cut)
        unit(end)
        action, field = mass(), mass()
        ratio = F(self.k, self.length)
        add_scaled(action, keep, price)
        add_scaled(action, end, a*ratio)
        add_scaled(field, Wfield, a)
        add_scaled(field, Hfield, b)
        assert sum(action.values()) == price+a*ratio
        for f in fs:
            C, last = mean(cut, f), mean(end, f)
            w = integrate(self.E, Wfield, f)
            h = integrate(self.E, Hfield, f)
            joint = integrate(self.E, field, f)
            rows = sum(p*sum(f[D]-f[D-{j}] for j in D) for D, p in cut.items())
            start = sum(p*f[A & H] for A, p in self.nu.items())
            assert sum(w[j]*z for j, z in self.x.items())-rows == ratio*(last-start)
            for O in self.comps:
                I = sum(p*f[O & D] for D, p in cut.items())
                U = sum(p*f[(O & H) | D] for D, p in cut.items())
                assert I+U <= 2*C+pair(O, self.x, w)+ratio*last
                assert I+c*C <= (1+c+g/c)*mean(keep, f)+pair(O, self.x, h)
                assert I+a*U <= mean(action, f)+pair(O, self.x, joint)
                stats["restricted comparisons"] += 1
        return action, field, cut, a

    def trajectory_step(self, law, i, m, H):
        t, k = F(i, m), self.k
        nxt, field, pre = mass(), mass(), mass()
        for (X, A), p in law.items():
            D = X & H
            assert A in self.bases and not A & D
            nxt[X, A] += p*(1-F(k, i))
            for (row, j), a in self.matrix[A].items():
                w = p*a/i
                if j in D or (row == j and j in self.real):
                    r = one if j in D else t
                    vacant = self.dummy-(A-{row})
                    new = (A-{row}) | {min(vacant)}
                    nxt[X, new] += w*r
                    nxt[X, A] += w*(1-r)
                else:
                    nxt[X, (A-{row}) | {j}] += w
            add_scaled(pre, thinning_law(A, t), p)
            for j in self.E:
                if j in self.dummy or j in D:
                    add_atom(field, j, A, empty, zero, p)
                    continue
                gate = 1-t if j in A else one
                for row, r in self.pi[A, j].items():
                    for S, w in thinning_law(A-{row}, t).items():
                        assert S | {j} in self.ind
                        add_atom(field, j, A, S, gate, p*r*w)
            stats["joint walk states"] += 1
        nxt = {a: p for a, p in nxt.items() if p}
        unit(nxt)
        unit(pre)
        assert all(B in self.bases and not B & X & H for X, B in nxt)
        for X, prob in self.X.items():
            for j in self.real:
                before = sum((p for (Y, A), p in law.items()
                              if Y == X and j in A), zero)/prob
                after = sum((p for (Y, A), p in nxt.items()
                             if Y == X and j in A), zero)/prob
                if j in X & H:
                    assert before == after == 0
                else:
                    z = self.x[j]
                    assert after == before+(z-(1+t*z)*before)/i
                    assert t*after == (t-F(1, m))*before + z*(1-t*before)/m
                stats["inclusion recurrences"] += 1
        return nxt, field, pre

    def run(self, m, length):
        # Smaller grids keep the full probability trees tractable. We use the
        # exact sampled grid weights and the measured omission masses below.
        self.first_walk(length)
        E, k, real, x = self.E, self.k, self.real, self.x
        fs = list(self.functions())
        options = [(real, one, F(1, 4))]
        for r in range(1, 11):
            d = F(r, 30)
            H = frozenset(j for j in real if 1-x[j] <= d)
            options.append((H, cs[r], d*(1-d)))
        extra = {r: self.aux(*args, fs) for r, args in enumerate(options)}
        weights = {}
        scale = one
        for i in range(m, k, -1):
            weights[i] = scale/m
            scale *= 1-F(i, (i-1)*m)
        assert 0 < scale < 1
        err = sum(abs(weights.get(i, zero) -
                      (lo(1-F(i, m))-lo(1-F(i-1, m)))) for i in range(1, m+1))
        assert err < F(k+2, m)
        law = {(X, self.dummy): p for X, p in self.X.items()}
        action, atoms, measure = mass(), mass(), mass()
        total_atom = zero
        delta = F(1, m)
        phi = [f[empty] for f in fs]
        for i in range(k+1, m+1):
            t, omega = F(i, m), weights[i]
            active = [r for r, s in enumerate(sgrid) if t <= s]
            if active:
                # row r concerns (s_r,s_{r-1}], while the first phase
                # (0,s_10] uses the full restriction with index zero.
                r = 0 if max(active) == 10 else 1+max(active)
                H = options[r][0]
                ac, field, cut, a = extra[r]
                add_scaled(action, ac, omega)
                add_scaled(atoms, field, omega)
                total_atom += omega
                if r == 0:
                    add_scaled(measure, self.X, omega*a)
            else:
                H, cut = empty, None
            nxt, vfield, pre = self.trajectory_step(law, i, m, H)
            add_scaled(atoms, vfield, omega)
            total_atom += omega
            add_scaled(measure, pre, omega)
            old, new = mass(), mass()
            for (_, A), p in law.items():
                old[A] += p
            for (_, A), p in nxt.items():
                new[A] += p
            for n, f in enumerate(fs):
                before = mean(pre, f)
                after = sum(p*mean(thinning_law(A, t), f) for A, p in new.items())
                der = sum(p*sum(
                    sum(z*(f[S | {row}]-f[S]) for S, z in thinning_law(A-{row}, t).items())
                    for row in A) for A, p in old.items())
                v = integrate(E, vfield, f)
                xv = sum(v[j]*x[j] for j in E)
                assert after-before == delta*(xv-der)
                assert before-phi[n] >= delta*der
                assert before <= F(i, i-1)*phi[n]
                assert after >= phi[n]+delta*xv
                for O in self.comps:
                    I = zero if cut is None else sum(p*f[O & D] for D, p in cut.items())
                    union = sum(p*f[O | S] for S, p in pre.items())
                    assert after >= (1-delta*F(i, i-1))*phi[n]+delta*(union-I-pair(O, x, v))
                    stats["one-step comparisons"] += 1
                phi[n] = after
            law = nxt
        add_scaled(action, new)
        Z = sum(action.values())
        M0 = total_atom/Z
        assert 0 < M0 <= 2
        assert all(S in self.ind for S in action)
        omission = min(sum(p for S, p in measure.items() if j not in S) for j in real)
        for f in fs:
            field = integrate(E, atoms, f)
            lhs = mean(action, f)
            for O in self.comps:
                rhs = sum(p*f[O | S] for S, p in measure.items())
                assert lhs+pair(O, x, field) >= rhs >= omission*f[O]
                stats["collected comparisons"] += 1
        norm_atoms = {key: p/total_atom for key, p in atoms.items()}
        self.feedback(fs, {S: p/Z for S, p in action.items()}, norm_atoms,
                      M0, omission/Z)
        stats["enumerated experiments"] += 1

    def feedback(self, fs, action, law, M0, coarse):
        """Both signs and both bit outcomes, conditional on every atom."""
        E, N, k, x = self.E, len(self.E), self.k, self.x
        unit(action)
        supports = {j: mass() for j in E}
        for (j, W, S, gate), p in law.items():
            assert W in self.ind and S <= W-{j} and S | {j} in self.ind
            supports[j][W] += p
        Wlaw = supports[0]
        unit(Wlaw)
        assert all(s == Wlaw for s in supports.values())
        safeguard = mass()
        for W, p in Wlaw.items():
            add_scaled(safeguard, thinning_law(W, F(1, 2)), p)
        unit(safeguard)
        probs = {j: (x[j]+F(k, N))/(2*k) for j in E}
        unit(probs)
        valuebound = 10*N/q
        eta, lam = q*q/(512*k*k), q*q/(2048*N*k)
        assert valuebound*lam <= 1
        for f in fs:
            B, R = mean(action, f), mean(safeguard, f)
            gatefield = integrate(E, law, f)
            Qj, Gmean = mass(), mass()
            # Aggregate by (j, sign, gate, observed value) before the bit.
            signals = mass()
            for (j, W, S, gate), p in law.items():
                for sig in (-1, 1):
                    Y = f[S | {j}] if sig > 0 else f[S]
                    Qj[j] += p*Y/2
                    signals[j, sig, gate, Y] += p*probs[j]/2
                    stats["feasible sign branches"] += 1
            unit(signals)
            assert all(Qj[j] <= 4*R+f[frozenset({j})] for j in E)
            Q = sum(probs[j]*Qj[j] for j in E)
            # All non-probe outcomes have X_t=Y. Keep both moments.
            first = (1-2*q)*B+q*R
            second = sum(((1-2*q)*action.get(S, zero)+q*safeguard.get(S, zero))
                         *f[S]**2 for S in self.ind)
            mom1, mom2 = dict.fromkeys(self.comps, first), dict.fromkeys(self.comps, second)
            probed_bit = zero
            for (j, sig, gate, Y), p in signals.items():
                for bit, cond in ((0, 1-Y), (1, Y)):
                    if not cond:
                        continue
                    weight = p*q*cond
                    G = 2*(1-3*q)*M0*sig*gate*bit/(q*probs[j])
                    assert abs(G) <= 8*N/q
                    ell = eta*G*(x[j]+F(k, N))
                    assert abs(ell) <= F(1, 2) and ell*ell <= eta*bit/8
                    Gmean[j] += weight*G
                    probed_bit += weight*bit
                    for O in self.comps:
                        X = Y+(int(j in O)-x[j])*G-F(bit, 4)
                        assert abs(X) <= valuebound
                        mom1[O] += weight*X
                        mom2[O] += weight*X*X
                    stats["probe bit branches"] += 1
            assert probed_bit == q*Q
            assert all(Gmean[j] == (1-3*q)*M0*gatefield[j] for j in E)
            for O in self.comps:
                H = sum(f[frozenset({j})] for j in O)/k
                expected = first+3*q*Q/4+pair(O, x, Gmean)
                assert mom1[O] == expected
                assert expected >= (1-3*q)*coarse*f[O]+q*(B+R+3*Q/4)
                assert mom2[O] <= 512*N*k/q*(B+R+Q+H)
                assert mom1[O]-lam*mom2[O] >= (1-3*q)*coarse*f[O]-q*H/4
                stats["online moment controls"] += 1


def experiments():
    # Rank one, parallel elements, a nonstationary uniform matroid, and
    # an extreme face with real and dummy zero columns.
    cases = [
        ([{0, 1}], 1, [(0,), (1,)], [F(1, 16), F(15, 16)], 16, 3),
        ([{0, 1}, {2}], 2, [(0, 2), (1, 2), (0, 3)],
         [F(1, 2), F(1, 5), F(3, 10)], 12, 4),
        ([{0}, {1}, {2}], 2, [(0, 1), (2, 3)],
         [F(13, 16), F(3, 16)], 16, 3),
        ([{0}, {1}, {2}], 2, [(0, 1)], [one], 12, 2),
        ([{0, 1}, {2}], 2, [(3, 4)], [one], 12, 2),
        ([{0, 1}, {2, 3}], 2, [(0, 2), (1, 3)],
         [F(5, 6), F(1, 6)], 12, 4),
    ]
    for groups, k, items, weights, m, length in cases:
        Experiment(groups, k, items, weights).run(m, length)
    assert stats["nonstationary steps"] and stats["zero column fallback"]


def update_controls():
    # Exact nonzero feasible update points on a two-vertex simplex.
    # At x=(1/2,1/2), shift=1/2, the gap is bounded by the residual
    # of the two gradient coordinates. Production step size is used.
    eta = q*q/512
    for sign in (-1, 1):
        for scale in (one, F(1, 2), F(3, 4)):
            G = sign*4*(1-3*q)*scale/q
            ell = eta*G
            d = ell/2
            y = (F(1, 2)+d, F(1, 2)-d)
            grad = (1-1/(1+d)-ell, 1-1/(1-d))
            gap = y[0]*grad[0]+y[1]*grad[1]-min(grad)
            assert 0 < abs(d) < F(1, 2) and 0 <= gap <= eta/8
            # Potential difference uses log(1-d^2) >= -d^2/(1-d^2).
            for u in (0, 1):
                ratios = (F(1, 2)+u, F(3, 2)-u)
                diff_lower = (-d*d/(1-d*d) + ratios[0]*(1-1/(1+d))
                              + ratios[1]*(1-1/(1-d)))
                assert G*(u-F(1, 2)) <= diff_lower/eta+F(1, 4)
                stats["production step inequalities"] += 1
    # Explicit inner routine with larger tolerance for a short test of descent.
    b, tau = F(1, 2), F(1, 3)
    xi = tau*b*b/2
    for impulse in (F(1, 2), F(2), F(-1, 2)):
        y = [zero, one]
        for moves in range(1000):
            grad = [1-1/(b+y[j]) - (impulse if j == 0 else 0) for j in range(2)]
            i = grad.index(min(grad))
            gap = sum(grad[j]*y[j] for j in range(2))-grad[i]
            if gap <= tau:
                break
            assert xi*gap-xi*xi/(b*b) >= xi*tau/2
            y = [(1-xi)*v+xi*int(j == i) for j, v in enumerate(y)]
            assert sum(y) == 1 and min(y) >= 0
            assert all((xi.denominator**(moves+1)) % v.denominator == 0 for v in y)
            stats["rational inner moves"] += 1
        else:
            raise AssertionError("gap did not converge")
    for t in range(1, 31):
        # Check the per-draw dyadic discrepancy on a small unequal law.
        weights = (F(1, t+2), F(1, 4), F(3, 4)-F(1, t+2))
        for bits in (2, 4, 6):
            cells = 1 << bits
            counts = Counter(sum(F(i, cells) >= y for y in
                                 (weights[0], weights[0]+weights[1]))
                             for i in range(cells))
            tv = sum(abs(F(counts[j], cells)-weights[j]) for j in range(3))/2
            assert tv <= F(2, cells)
            stats["dyadic draws"] += 1


def obstructions():
    E = frozenset(range(2))
    f = {S: F(int(0 in S and 1 not in S)) for S in power(E)}
    x = {0: one, 1: F(7, 8)}
    O = frozenset({0})
    v = {j: f[E]-f[E-{j}] for j in E}
    assert submod(E, f) and f[E] == 0 and pair(O, x, v) == F(7, 8) < f[O]
    # Hidden balanced cuts. Check each table and every pair of marginals.
    eps = F(1, 8)
    for m in range(1, 5):
        E = frozenset(range(2*m))
        for signs in product((0, 1), repeat=m):
            A = frozenset(2*i+j for i, j in enumerate(signs))
            f = {}
            for S in power(E):
                x, y = F(len(S & A), m), F(len(S-A), m)
                s, d = x+y, x-y
                f[S] = s-s*s/2+max(zero, abs(d)-eps)**2/2
                assert 0 <= f[S] <= 1
                if abs(d) <= eps:
                    assert f[S] == s-s*s/2
            assert f[A] == 1-eps+eps**2/2 and submod(E, f)
            stats["hidden partition tables"] += 1
    assert (1-hi(one))*(1-eps+eps*eps/2) > F(1, 2)

    # Direct transcript enumeration of the lower bound with two groups.
    E = frozenset(range(7))
    spoiler = 6
    groups = (frozenset(range(3)), frozenset(range(3, 6)))
    for D in (E-{spoiler},)+tuple(frozenset({j}) for j in range(6)):
        f = {S: F(int(bool(S & D) and spoiler not in S)) for S in power(E)}
        assert submod(E, f)
        assert f[E] == 0 and f[D] == 1
    assert (F(15, 16)**2/(F(1, 32)*F(31, 32))) <= 32
    assert beta*F(31, 32)-F(1, 32)-F(30, 32)*(F(1, 3)+F(1, 64)) > F(1, 40)
    for a in groups[0]:
        for b in groups[1]:
            paths = {(): one}
            for t in range(5):
                nxt = mass()
                for history, p in paths.items():
                    h = sum((2**i)*z for i, z in enumerate(history))
                    if h % 7 == 4:
                        action = {spoiler, 4}
                    elif h % 7 == 5:
                        action = set()
                    else:
                        action = {h % 3, 3+(h+t) % 3}
                    def response(secret):
                        if not action or spoiler in action:
                            return zero
                        return F(1, 32)+F(15, 32)*(int(secret in action)+int(b in action))
                    p0, p1 = response(None), response(a)
                    if p1 != p0:
                        assert a in action
                        assert (p0-p1)**2/(p1*(1-p1)) <= F(32, 2**2)
                    nxt[history+(0,)] += p*(1-p1)
                    nxt[history+(1,)] += p*p1
                    stats["binary transcript nodes"] += 1
                unit(nxt)
                paths = nxt
    for n in range(4, 40):
        for k in range(1, n-2):
            d = n-k-1
            r = min(k, d//2)
            m = 1+d//r
            assert m >= 3 and r*m+k-r+1 <= n
            assert r*r*m >= r*d and 3*r >= min(k, d)
            stats["lower bound dimensions"] += 1


def directed_cut_grid():
    """Full action and field for one rank-two instance, with outward rounding.

    Both real columns have x=1. The first walk stays at {a,b}. All paid
    restrictions have value zero and paired field contribution one for
    O={a,dummy}. In the second walk p is a single inclusion probability,
    r the joint one. The real elements are exchangeable. Use OLD p and r
    to accumulate the field before advancing either probability.
    """
    m = 2 * 10**6
    scale = 10**32
    step = scale // m
    assert step * m == scale
    stop = int(m * sgrid[0])
    assert stop == 760000
    prices = [(int(m*sgrid[-1]), F(3, 2) + F(2, 3*m))]
    for j in range(10, 0, -1):
        d = F(j, 30)
        a, _, price = restriction_price(cs[j], d*(1-d))
        prices.append((int(m*sgrid[j-1]), price + 2*a/m))
    prices.append((m, zero))
    # Accumulating an omega-weighted sum amounts to discounting the
    # previous partial sum by 1-i/((i-1)m), then adding the new term / m.
    cost_lo = cost_hi = field_lo = field_hi = 0
    p_lo = p_hi = r_lo = r_hi = 0
    start = 2
    cube = m**3
    for end, price in prices:
        low = step * price.numerator // price.denominator
        high = -(-step * price.numerator // price.denominator)
        assert (end <= stop) == bool(price)
        for i in range(start+1, end+1):
            den = (i-1)*m
            num = den-i
            cost_lo = num*cost_lo//den + low
            cost_hi = -(-num*cost_hi//den) + high
            field_lo = num*field_lo//den
            field_hi = -(-num*field_hi//den)
            if i <= stop:
                field_lo += step
                field_hi += step
                continue
            # t*p - t^2*r is the paired trajectory marginal, t=i/m.
            field_lo += (m*i*p_lo - i*i*r_hi)//cube
            field_hi -= (i*i*r_lo - m*i*p_hi)//cube
            # r' = (1-2/i-2/m)r + 2p/i, p' = (1-1/i-1/m)p + 1/i.
            den = i*m
            joint = den-2*(i+m)
            single = den-i-m
            assert 0 < joint < single
            r_lo = (joint*r_lo + 2*m*p_lo)//den
            r_hi = -(-(joint*r_hi + 2*m*p_hi)//den)
            p_lo = (single*p_lo + scale*m)//den
            p_hi = -(-(single*p_hi + scale*m)//den)
            assert 0 <= r_lo <= r_hi <= p_hi <= scale and p_lo <= p_hi
        start = end
    assert start == m and 0 < cost_lo <= cost_hi and 0 < field_lo <= field_hi
    # The final action earns p-r. Include the full unit action mass in Z.
    lower = F(p_lo-r_hi+field_lo, scale+cost_hi)
    upper = F(p_hi-r_lo+field_hi, scale+cost_lo)
    assert gamma < F("0.402122200309707699890") < lower <= upper
    assert upper < F("0.402122200309707699892") < F("0.402123")
    stats["rank-two directed-cut steps, full action and field"] += m-2
    print("  Rank-two directed cut: 0.402122200309707699890 < comparison"
          " < 0.402122200309707699892")


def boundary_checks():
    """Check the closed upper endpoint of every inclusion threshold."""
    for j in range(1, 11):
        d = F(j, 30)
        for v, target in ((d, j-1), (d + F(1, 10**10), j)):
            through = sgrid[10]
            for r in range(10, 0, -1):
                if v <= F(r, 30):
                    through = sgrid[r-1]
            assert through == sgrid[target]
            stats["suppression boundaries and right limits"] += 1



def nonmonotone_checks():
    schedule()
    boundary_checks()
    scalar_profiles()
    directed_cut_grid()
    enumerate_base_families()
    small_tables()
    experiments()
    update_controls()
    obstructions()
    assert stats["enumerated experiments"] == 6
    assert stats["one-step comparisons"] == 3807
    assert stats["collected comparisons"] == stats["online moment controls"] == 342
    for name, count in sorted(stats.items()):
        print("  {}  {}".format(count, name))


def main():
    print("Monotone rewards")
    monotone_checks()
    print("Non-monotone rewards")
    nonmonotone_checks()
    print("PASS  All finite checks used integer or rational arithmetic.")


if __name__ == "__main__":
    main()
