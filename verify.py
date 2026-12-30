#!/usr/bin/env python3
"""Finite checks for one-point adversarial submodular bandits.

Use Python 3.8+ with assertions. Each suite reads no files. The factor
uses one tangent and rational bounds. Pass --decimal to add the independent
closed-cell check. The examples exercise finite laws only.
"""

if not __debug__:
    raise RuntimeError("Run with assertions enabled.")


def monotone():
    """Scheduled and Euclidean comparisons, updates, minimax and transcripts."""
    from collections import Counter, defaultdict
    from fractions import Fraction as F
    from functools import lru_cache
    from itertools import combinations, combinations_with_replacement, permutations, product
    from math import comb, factorial, gcd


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



    monotone_checks()


def independent_sets():
    """One tangent, restricted optimum, batches and short single-exchange grids."""
    from fractions import Fraction as F
    from itertools import product, combinations, permutations
    from collections import defaultdict, Counter
    from functools import lru_cache
    S = 10**30
    stats = Counter()


    class I:
        def __init__(self, x, y=None, raw=False):
            if raw:
                self.l, self.u = x, y
            elif isinstance(x, I):
                self.l, self.u = x.l, x.u
            else:
                assert not isinstance(x, float) and not isinstance(y, float)
                self.l = (S*F(x))//1
                self.u = -((-S*F(x if y is None else y))//1)
            assert self.l <= self.u

        def __neg__(a):
            return I(-a.u,-a.l,True)

        def __add__(a,b):
            b = I(b)
            return I(a.l+b.l,a.u+b.u,True)

        __radd__ = __add__

        def __sub__(a,b):
            return a + (-I(b))

        def __rsub__(a,b):
            return I(b) + (-a)

        def __mul__(a,b):
            b = I(b)
            t = a.l*b.l, a.l*b.u, a.u*b.l, a.u*b.u
            return I(min(t)//S, -((-max(t))//S),True)

        __rmul__ = __mul__

        def __truediv__(a,b):
            b = I(b)
            assert b.l > 0
            return a*I(S*S//b.u, -((-S*S)//b.l),True)

        def __rtruediv__(a,b):
            return I(b)/a

        def __pow__(a,n):
            assert isinstance(n,int) and n>=0
            t=I(1)
            while n:
                if n%2: t=t*a
                n//=2
                if n: a=a*a
            return t

        def __lt__(a,b):
            return a.u < I(b).l

        def __gt__(a,b):
            return a.l > I(b).u

        def bounds(a, places=12):
            scale=S//10**places
            return (a.l//scale, -((-a.u)//scale))


    def exp(x):
        x=I(x)
        if x.u<=0 and x.l<0:
            return 1/exp(-x)
        assert 0<=x.l<=x.u<=2*S
        a=b=I(1)
        for i in range(1,17):
            b=b*x/i
            a=a+b
        return a+I(0,(2*b*x/17).u,True)

    def log_ratio(y):
        # Only the auxiliary maximum in Appendix B requires a logarithm.
        r=(y-1)/(y+1)
        assert 0<r<1
        q=r*r
        a=I(0)
        for j in range(59,-1,-1):
            a=a*q+I(1)/(2*j+1)
        return 2*r*a+I(0,(2*r**121/(121*(1-q))).u,True)

    def moments(a,v):
        # Integrals of exp(vt) and t exp(vt) from 0 to a.
        if v.l==v.u==0:
            return a,a*a/2
        ev=exp(v*a)
        k0=(ev-1)/v
        return k0,(a*ev-k0)/v

    E=exp(1)

    def curvature():
        # Section 4, uniformly in the closed rectangle used again in Appendix B.
        h=I("1.26","1.275")
        price=I(".03",".0302")
        assert I("2.71")<E<I("2.72") and exp(h)<I("3.6")
        z=I(0,1)
        ehz=exp(h*z)
        m=price*(z+2*(ehz-1))
        assert m.l>=0 and m<I(".19") and 1+E*m<I("1.52")<exp(I(".5"))
        assert I(".105")<price*(1+2*h*ehz)<I(".31")
        assert I(".09")<2*price*h*h*ehz<I(".36")
        assert price*(1+2*h)<I(".108")
        # Bound s' after collecting the m terms.
        assert (I("1.275")-I(2)/3)*m+I(".108")<2/(3*E)
        assert 24**2*E<40**2
        # Both inequalities are affine in z.
        for x in (F(0),F(1)):
            bracket=1-x/4-F(2,3)
            assert bracket>0
            assert F(1,40)+bracket*F(".105")+F(".045")*x>=F(".06")
        assert I(1)/3+2*(E-1)*I(".31")+I(".36")<2
        # Bounds at the split used by the archived curvature estimate.
        assert price*(1+2*h*exp(h*I(".7")))<I(".23")
        assert 2*price*h*h*exp(h*I(".7"))>I(".19")
        assert E*I(".36")<1

    def main_certificate():
        curvature()
        H,lam,z=I("1.275"),I(".03"),I(".8485")
        Z=1+2*lam*exp(H)
        ehz=exp(H*z)
        m=lam*(z+2*(ehz-1))
        mp=lam*(1+2*H*ehz)
        w=1/E+m
        left=F(".6726777881271")
        right=left+F(1,10**13)
        assert w*exp(left)<1<w*exp(right)
        k0,k1=moments(I(left,right),1-z)
        ratio=(m+w*k0+lam*(1-z))/Z
        slope=-w*k1+z*k0*mp-lam
        assert I(".418534077782")<ratio<I(".418534077783")
        assert 0<slope<I(".000015")
        assert Z>1
        # Minimize the supporting quadratic using Z > 1.
        floor=F(".418534075")
        assert F(".418534077782")-F(".000015")**2/F(".12")>floor
        assert F(".000015")==F(".03")*F(".0005")
        rho=F(1,10**8)
        d=rho**4
        assert (floor-20*rho)/(1+24*rho)>F(".41853377")>F(".41852")
        print("At z=0.8485, A/Z0 and A' scaled by 10^12:",ratio.bounds(),slope.bounds())
        print("Uniform A/Z0 > 0.418534075, finite factor > 0.41853377")
        # uniform scalar slack for the batch and deletion inequalities and mesh estimates
        assert 1-2*d/(1-d)>=1/(1+4*d)
        assert (1+4*d)/(1-d)**2<3
        assert 4*(1+4*d)/(1-d/(1-d))<16
        assert (1+4*d)/(1-d/(1-d))<1+7*d
        assert (1+7*d)/(1-2*rho)<3
        assert 3/(1-d)**2 < 10
        assert (7*d+d*d)/(1-2*rho)<12*d
        assert 13*d/rho + 6*d/rho**2+10*d/rho<40*d/rho**2
        assert 10*(d/rho**2+d)+7*d+(1+7*d)*d*d+4*rho+2*rho+d+40*d/rho**2<100*rho
        assert F(".03")*2*4*(2+F("1.275")/2)<2
        assert (1+7*d)**2/2+F(15,2)<10
        assert 2*d+3*rho+40*d+2*rho<8*rho
        assert 2*rho+2*rho+8*d+40*d+2*rho<8*rho
        assert 16*rho+d<20*rho
        pi=rho*rho
        assert 1/(1-pi)<=1+7*pi
        assert 40*pi<rho and 2*pi+3*rho+40*pi+2*rho<8*rho
        assert 2*rho+2*rho+8*pi+40*pi+2*rho<8*rho
        assert 16*rho+pi<20*rho
        assert (1+7*pi)**2/2+7<10
        # With two copies of a negative singleton, retention 1/2 gives
        # expected value 1/4, strictly below the concave chord 1/2.
        assert (1-F(1,2))**2 < F(1,2)
        assert d/rho**2==rho**2 and rho%d==0 and F("1.275")%rho==0
        # Adaptive conversion and label lower bound
        q=F(1,10**6)
        paid=(1-4*q)*(1-q)*F(".41852")-q/4
        assert paid==F(".41851765740167408")>F(".4185")
        K=100/(q*d*rho)
        assert K==10**48 and 64*K*K/q==64*10**102 and 10**5*K*K/q**2==10**113
        print("Adaptive coefficient after losses:",paid,"= 0.41851765740167408")
        assert 3*(2+4+6*16+32+4)<10**4
        assert F(10**4,10**5)<F(1,4)
        assert F(10,10**5)<1
        assert 8*8==64
        assert (F(201,500)*31/32-F(1,32)-F(30,32)*(F(1,3)+F(1,64))==F(3973,128000)>F(1,40))
        assert F(".4185")*31/32-F(1,32)-F(30,32)*(F(1,3)+F(1,64))>F(1,40)
        assert F(31,1024)*32 >= F(15,16)**2

        # A rational choice approaching the restricted optimum from below.
        H,lam,z=I("1.273971274"),I(".030143763"),I(".8474215")
        Z=1+2*lam*exp(H)
        ehz=exp(H*z)
        m=lam*(z+2*(ehz-1))
        mp=lam*(1+2*H*ehz)
        w=1/E+m
        left,right=F(".67218605462"),F(".67218605464")
        assert w*exp(left)<1<w*exp(right)
        k0,k1=moments(I(left,right),1-z)
        assert (m+w*k0+lam*(1-z))/Z>I(".418534456")
        assert I("-1e-8") < -w*k1+z*k0*mp-lam < I("1e-8")
        floor=F(".418534455")
        assert F(".418534456")-F("1e-8")**2/F(".12")>floor
        rho=q=F("1e-10")
        assert F("1.273971274")%rho==0
        assert F(".0302")*2*4*(2+F("1.275")/2)<2 and 800*F(".0302")<25
        gamma=F(".418534451")
        assert (floor-20*rho)/(1+25*rho)>gamma
        assert (1-4*q)*(1-q)*gamma-q/4>F(".41853445")
        K=100/(q*rho**5)
        assert rho**(-8)==10**80 and 64*K*K/q==64*10**134
        assert 10**5*K*K/q**2==10**149
        print("Retuned adaptive coefficient exceeds 0.41853445")


    def earlier():
        s=[I(j)/10000 for j in (3800,3786,3761,3725,3674,3605,3515,3398,3250,3062,3000)]
        c=[I(j)/100 for j in (0,29,42,52,61,68,75,80,85,89,92)]
        ell=(exp(s[-1]-1)-1/E)/3
        Z1=1+I("4.5")*ell
        rows=[]
        for r in range(11):
            v=I(r)/30
            t=s[r]
            if r:
                price=2*(1+c[r]+v*(1-v)/c[r])/(2+c[r])
                Z1+=price*(exp(s[r-1]-1)-exp(t-1))
            assert 2/E+ell-(3-t*t)*exp(t-1)/2>0
            rows.append(v*(moments(I(1),v)[0]/E+ell)+(1-v)*(exp(t-1)*(1+moments(1-t,v)[0])-1/E))
        assert all(rows[0]<a for a in rows[1:])
        val=rows[0]/Z1
        assert I(".40212234")<val<I(".40212236")
        a=I(".40131")
        assert exp(1-3*a/2)<1+a*(E-I("1.5"))
        print("Prior schedule minimum scaled by 10^12:",val.bounds())


    def dual(z,s):
        a=1-s
        v=1-z
        k0,k1=moments(a,v)
        b=z*k0
        w=exp(-a)
        m=w-1/E
        val=m*(1-b)+w*k0
        h=log_ratio((b*(2-z)-v)/(2*b*v))/z
        ell=m/(z+2*(exp(h*z)-1))
        gap=val-b*z*exp(-v*h)
        der=-w*k1+ell*(b*(1+2*h*exp(h*z))-1)
        return gap,der,val,h,ell,b

    def crossing():
        # Appendix B: a continuous zero of G crosses the two vertical faces.
        left,right=F(".84742150116"),F(".84742150119")
        box=I(left,right)
        sl,sr=F(".3278139472"),F(".3278139487")
        _,_,val,h,ell,b=dual(box,I(sl,sr))
        assert I("1.26")<h<I("1.275") and I(".0300")<ell<I(".0302")
        assert I(".59")<b<I(".61") and box<I(".85")
        assert I(".41853445")<val<I(".41853447")
        assert dual(box,I(sl))[0]<0<dual(box,I(sr))[0]
        for x,L,sign in [(left,F(".327813947910"),-1),(right,F(".327813947954"),1)]:
            U=L+F(1,10**12)
            assert sl<L<U<sr
            assert dual(I(x),I(L))[0]<I("-1e-13")
            assert dual(I(x),I(U))[0]>I("1e-13")
            assert sign*dual(I(x),I(L,U))[1]>I("1e-11")
        print("Restricted mixture saddle interval scaled by 10^12:",val.bounds())

    # Finite probability laws. Use element bits and coefficient vectors on f tables.
    def bits(B):
        return tuple(1 << i for i in range(B.bit_length()) if B & (1 << i))


    def subsets(A):
        mask=A
        while True:
            yield A
            if A == 0:
                break
            A = (A-1) & mask


    def thin(A, ret):
        for U in subsets(A):
            p=F(1)
            for j in bits(A):
                s=ret[j] if isinstance(ret,dict) else ret
                p*=s if U&j else 1-s
            if p:
                yield U,p


    def submodular(f):
        N=len(f)-1
        return all(f[a|i]+f[a|j]>=f[a]+f[a|i|j] for a in range(N+1)
                   for i,j in combinations(bits(N^a),2))


    def tables(N):
        if N==7:
            fs=[g for g in product(range(3),repeat=8) if submodular(g)]
            assert len(fs)==635
            return fs
        ans=[tuple(int(bool(i&S) and not j&S) for S in range(N+1))
             for i in bits(N) for j in bits(N) if i!=j]
        ans.extend(tuple(int(bool(S&A) and not (S&b)) for S in range(N+1))
                   for A in subsets(N) for b in bits(N^A))
        ans.extend(tuple(min(len(bits(S)),r) for S in range(N+1)) for r in range(1,5))
        assert all(map(submodular,ans))
        return ans


    def vec():
        return defaultdict(F)


    def add(out,v,c=F(1)):
        for i,a in v.items():
            out[i]+=c*a
        return out


    def masslaw(A,t):
        return dict(thin(A,t))


    def marginal(A,j,t):
        ans=vec()
        for U,p in thin(A & ~j,t):
            ans[U|j]+=p
            ans[U]-=p
        return ans


    def checklaw(P):
        assert sum(P.values())==1 and all(v>=0 for v in P.values())


    def nonneg(v,fs,name):
        # clear denominators once per linear inequality
        from math import gcd
        D=1
        for x in v.values():
            D=D*x.denominator//gcd(D,x.denominator)
        row=[(j,int(a*D)) for j,a in v.items() if a]
        for f in fs:
            assert sum(a*f[j] for j,a in row)>=0,(name,row,f)
        stats[name]+=len(fs)


    def equal(v,w):
        assert all(v.get(j,0)==w.get(j,0) for j in set(v)|set(w))


    def finite(N,parallel):
        fs=tables(N)
        # two dummies, rank two; optional parallel class {1,2}
        full=N | ((N+1)*3)
        def indep(A):
            return len(bits(A))<=2 and (not parallel or A&3!=3)
        bases=[A for A in subsets(full) if len(bits(A))==2 and indep(A)]
        @lru_cache(None)
        def row(A,C,j):
            for P in permutations(bits(A)):
                perm=dict(zip(bits(C),P))
                if all((not col&A or col==i) and indep((A^i)|col) and
                       ((A^i)|col) in bases for col,i in perm.items()):
                    return perm[j]
            raise AssertionError("Hall")
        for B,C in product(bases,repeat=2):
            assert set(row(B,C,j) for j in bits(C))==set(bits(B))
            stats["exchange bijections"]+=1
        # a list with nontrivial column conditionals and dummy mass
        pool=[1|4, 2|(N+1), 4|((N+1)*2)]
        if N>7:
            pool.append(1|8)
        assert all(B in bases for B in pool)
        x={j:F(sum(bool(j&C) for C in pool),len(pool)) for j in bits(full)}
        assert min(x.values())>0 and sum(x.values())==2
        d,t=F(1,25),F(3,5)
        choices=[(None,F(1)-d)]+[((C,j),d/(2*len(pool))) for C in pool for j in bits(C)]
        assert sum(p for _,p in choices)==1
        blank=full^N
        def advance(A,events,oldD,mode,active):
            B=A
            tags={}
            for i,event in enumerate(events):
                if event is None:
                    continue
                C,j=event
                l=row(B,C,j)
                B^=l
                tags.pop(l,None)
                if j&N and mode and (not j&active or j&oldD):
                    B |= min(bits(blank&~B))
                else:
                    B |= j
                    if j&N:
                        tags[j]=i
                assert B in bases
            return B,tags

        @lru_cache(None)
        def scores(A,j,t):
            # Score vs the full signed marginal, plus a cross moment before reward.
            V=vec()
            cross=F(0)
            for U,p in thin(A,t):
                a=(int(bool(U&j))-t)/(t*(1-t))
                V[U]+=p*a
                for l in bits(A^j):
                    cross+=p*a*(int(bool(U&l))-t)/(t*(1-t))
            equal(V,marginal(A,j,t))
            assert not cross
            return V

        for A,mode,active in [(blank,True,N^2),(1|4,True,N),(2|(N+1),True,N^1),
                              (1|4,False,N),(blank,False,N)]:
            end=vec()
            ref=vec()
            first=vec()
            unthin=vec()
            freq=vec()
            xf=vec()
            fields={j:vec() for j in bits(N)}
            ext={j:vec() for j in bits(N)}
            internal={j:vec() for j in bits(N)}
            laws=defaultdict(F)
            for pair in product(choices,repeat=2):
                events=tuple(r[0] for r in pair)
                prob=pair[0][1]*pair[1][1]
                for D,pD in thin(A&N,t):
                    B,tags=advance(A,events,D,mode,active)
                    weight=prob*pD
                    laws[B,tuple(sorted(tags.items()))]+=weight
                    for keep,pk in thin(3,t):
                        R=D
                        R0=allcols=D
                        seen=0
                        for i,e in enumerate(events):
                            if e:
                                j=e[1]&active
                                allcols |= j
                                if keep&(1<<i):
                                    R |= j
                                    if not j&seen:
                                        R0 |= j
                                seen |= j
                        val=weight*pk
                        ref[R]+=val
                        first[R0]+=val
                        unthin[allcols]+=val
                        # check collisions per table below by accumulating R,D
                        freq[D,R]+=val
                        # Outside forced marginals via a common focal slot.
                        # In full mode separate the internal terms exactly by D.
                        for j in bits(active):
                            cond=[C for C in pool if C&j]
                            for slot in range(2):
                                for C in cond:
                                    ev=list(events)
                                    ev[slot]=(C,j)
                                    new,labels=advance(A,ev,D,mode,active)
                                    if labels.get(j)!=slot:
                                        continue
                                    V=(D&new)&~sum(labels)
                                    for c,i in labels.items():
                                        if keep&(1<<i):
                                            V|=c
                                    V &= ~j
                                    assert (V&~R)==0 and indep(V|j)
                                    w=val/(2*len(cond))
                                    target=internal if j&D else ext
                                    target[j][V|j]+=w
                                    target[j][V]-=w
            checklaw(ref)
            checklaw(first)
            checklaw(unthin)
            V=add(vec(),ref)
            add(V,first,-(1-d/(1-d)))
            nonneg(V,fs,"first-occurrence comparison")
            V=add(vec(),first)
            add(V,unthin,-t)
            add(V,masslaw(A&N,t),t-1)
            nonneg(V,fs,"distinct proposal concavity")
            checklaw(laws)
            for (B,tag),p in laws.items():
                add(end,masslaw(B&N,t),p)
                for j,_ in tag:
                    add(fields[j],scores(B&N,j,t),p/(d*x[j]))
            checklaw(end)
            for j in bits(N):
                add(xf,fields[j],x[j])
                if mode:
                    equal(fields[j],ext[j])
                    stats["forced-score identities"]+=1
                else:
                    equal(fields[j],add(add(vec(),ext[j]),internal[j]))
                    equal(internal[j],add(vec(),fields[j],t*int(bool(j&A))))
                    stats["full signed-score identities"]+=1
            V=vec()
            add(V,end)
            add(V,xf,-d*t)
            add(V,masslaw(A&N,t*(1-d/2)**2),-1)
            nonneg(V,fs,"batch charge")
            V=vec()
            add(V,end,1+4*d)
            add(V,ref,-1)
            nonneg(V,fs,"reference")
            for f in fs:
                loss=sum(p*sum(max(0,f[R^j]-f[R]) for j in bits(R&~D))
                         for (D,R),p in freq.items())
                assert loss<=d*sum(f[R]*p for R,p in ref.items())/(1-d)**2
            stats["duplicate loss"]+=len(fs)
            for O in subsets(N):
                if not indep(O):
                    continue
                # Linear lower certificate for insertion using Lovasz on forced U alone.
                # Outside probability <= mass of R, inside >= 1-d for active O.
                # Inactive comparator elements are outside the guaranteed set.
                O=O&active
                inside=1-d
                outside=max([sum(p for R,p in ref.items() if R&j)
                             for j in bits(N&~O)]+[F(0)])
                V=vec()
                for j in bits(O):
                    add(V,ext[j])
                add(V,end,3*d)
                add(V,ref)
                V[O]-=max(F(0),inside-outside)
                nonneg(V,fs,"forced comparator")
        # Nonuniform three-step thinning. Check dense scores and telescoping.
        h=F(1,9)
        for A in sorted(set(B&N for B in bases)):
            old=masslaw(A,t)
            for ell in range(1,4):
                rates={j:t/(1+h*(1-x[j]))**ell for j in bits(A)}
                new=masslaw(A,rates)
                vs={}
                for j in bits(A):
                    vs[j]=vec()
                    for U,p in new.items():
                        vs[j][U]+=p*(int(bool(U&j))-rates[j])/(1-rates[j])
                    equal(vs[j],add(vec(),marginal(A,j,rates),rates[j]))
                for O in subsets(N):
                    if not indep(O):
                        continue
                    V=add(vec(),new,1+h)
                    add(V,old,-1)
                    for j in bits(A):
                        add(V,vs[j],h*(int(bool(j&O))-x[j]))
                    for U,p in new.items():
                        V[O&U]-=h*p
                    nonneg(V,fs,"nonuniform deletion")
                old=new
        for f in fs:
            for A in subsets(N):
                fair=sum(f[B] for B in subsets(A))
                assert 4*fair>=max(f[B] for B in subsets(A))*(1<<len(bits(A)))
        stats["table and fair-subset tests"]+=len(fs)



        # Independently collect the single-exchange comparison on a short grid with its own
        # exact inside/outside mass gap. No continuum estimate on this grid.
        if N!=7:
            return
        comparators=[O for O in subsets(N) if indep(O)]
        L,J,m=5,4,9
        h=F(1,3)
        lam0=F(3,100)
        pi=F(1,3)
        fac=1-pi/2
        w=F(1)
        weights={}
        for r in range(m,0,-1):
            t=fac**(m-r)
            b=t*pi/2
            w/=1+(1+7*pi)*b
            weights[r]=w*b
        state={A:F(1,len(pool)) for A in pool}
        actions=vec()
        field={j:vec() for j in bits(N)}
        rhs={O:vec() for O in comparators}
        for i in range(L):
            new=vec()
            for A,p in state.items():
                pp=p*lam0/L
                R=A&N
                for C in pool:
                    for j in bits(C):
                        l=row(A,C,j)
                        new[(A^l)|j]+=p/(2*len(pool))
                        if j&N:
                            add(field[j],marginal((A^l)&N,j,F(1)),pp/(len(pool)*x[j]))
                for O in comparators:
                    rhs[O][R|O]+=pp
                    rhs[O][R&O]+=pp
                for ell in range(1,J+1):
                    u={j:(1+h*(1-x[j]))**(-ell) for j in bits(R)}
                    aa=pp*2*h*(1+h)**(ell-1)
                    thinlaw=masslaw(R,u)
                    for O in comparators:
                        for T,pr in thinlaw.items():
                            rhs[O][T&O]+=pr*aa
                    for j in bits(R):
                        add(field[j],marginal(R,j,u),aa*u[j])
                add(actions,thinlaw,pp*2*(1+h)**J)
            checklaw(new)
            assert all(sum(p for B,p in new.items() if B&j)==x[j] for j in bits(full))
            state={B:p for B,p in new.items() if p}
        for A,p in state.items():
            actions[A&N]+=p*lam0*2/L
        state={blank:F(1)}
        for r in range(1,m+1):
            t=fac**(m-r)
            active=sum(j for j in bits(N) if t>x[j]/2)
            new=vec()
            for A,p in state.items():
                assert A&N&~active==0
                new[A]+=p*(1-pi)
                for C in pool:
                    for j in bits(C):
                        i=row(A,C,j)
                        B=A^i
                        gate=(1-t*int(bool(j&A))) if j&active else F(0)
                        if j&blank: gate=F(1)
                        new[B|j]+=p*pi*gate/(2*len(pool))
                        new[B|min(bits(blank&~B))]+=p*pi*(1-gate)/(2*len(pool))
                        if j&N:
                            add(field[j],marginal(B&N,j,t),p*weights[r]*gate/(len(pool)*x[j]))
                for T,pt in thin(A&N,t):
                    for O in comparators:
                        rhs[O][T|(active&O)]+=pt*p*weights[r]
            checklaw(new)
            assert set(new)<=set(bases)
            state={B:p for B,p in new.items() if p}
        for A,p in state.items():
            actions[A&N]+=p
        Zt=sum(actions.values())
        assert Zt==1+lam0*(2*(1+h)**J+F(2,L))
        for O in comparators:
            V=add(vec(),actions)
            for j in bits(N):
                add(V,field[j],int(bool(O&j))-x[j])
            assert sum(V.values())==Zt
            nonneg(add(add(vec(),V),rhs[O],-1),fs,"collected finite comparison")
            p={j:sum(v for T,v in rhs[O].items() if T&j) for j in bits(N)}
            gap=min([p[j] for j in bits(O)]+[sum(rhs[O].values())])-max([p[j] for j in bits(N^O)]+[0])
            assert gap>0
            V[O]-=gap
            nonneg(V,fs,"collected finite coverage")



    main_certificate()
    earlier()
    crossing()
    finite(7,False)
    finite(7,True)
    finite(15,True)
    assert stats["exchange bijections"]==377
    assert stats["forced-score identities"]==30
    assert stats["full signed-score identities"]==20
    assert stats["nonuniform deletion"]==176325
    assert stats["forced comparator"]==43675
    assert stats["duplicate loss"]==stats["batch charge"]==6590
    assert stats["collected finite comparison"]==stats["collected finite coverage"]==8255
    for name,count in sorted(stats.items()):
        print(name,count)


def closed_cells():
    """Optional independent diagnostic. No other suite uses its output."""
    from decimal import Decimal as D, Context, ROUND_FLOOR, ROUND_CEILING

    # Widen correctly rounded exp and ln by one representable step.
    lo = Context(prec=33, rounding=ROUND_FLOOR)
    hi = Context(prec=33, rounding=ROUND_CEILING)
    one, two, price, duration = map(D, ("1", "2", ".03", "1.275"))

    def exp_lo(x):
        return lo.next_minus(lo.exp(x))
    def exp_hi(x):
        return hi.next_plus(hi.exp(x))
    count = 32768
    e, inv = exp_lo(one), exp_hi(-one)
    # Use the smaller delay and larger hazard on each closed cell.
    # For z < 1, I = [exp(-z(1-s)) - exp(-1) - z*m]/(1-z).
    Z = hi.add(one, hi.multiply(hi.multiply(two, price), exp_hi(duration)))
    low, pos = one, None
    for i in range(count):
        l, z = lo.divide(D(i), D(count)), hi.divide(D(i+1), D(count))
        m = max(D(0), lo.multiply(price,lo.add(l,lo.multiply(two,
                      lo.subtract(exp_lo(lo.multiply(duration,l)),one)))))
        if z < one:
            s = max(D(0),lo.next_minus(lo.ln(lo.add(one,lo.multiply(e,m)))))
            b = exp_lo(lo.multiply(z,lo.subtract(s,one)))
            num = lo.subtract(lo.subtract(b,inv),hi.multiply(z,m))
            assert num > 0
            I = lo.divide(num,hi.subtract(one,z))
        else:
            s = hi.next_plus(hi.ln(hi.add(one,hi.multiply(exp_hi(one),m))))
            a = lo.subtract(one,s)
            I = lo.add(m,lo.multiply(a,lo.add(m,exp_lo(-one))))
        raw = lo.add(I,lo.multiply(price,lo.subtract(one,z)))
        if raw < low:
            low, pos = raw, i
    rho, q = D("1E-8"), D("1E-6")
    finite = lo.divide(lo.subtract(low,20*rho),hi.add(Z,24*rho))
    paid = lo.subtract(lo.multiply(lo.multiply(1-4*q,1-q),finite),q/4)
    target_paid = (1-4*q)*(1-q)*D(".41852")-q/4
    assert finite>D(".41852") and paid>target_paid>D(".4185")
    assert pos==27802 and finite>D(".418529970709")
    print("closed cells, worst index", count, pos)
    print("uniform lower bounds: continuous",lo.divide(low,Z),"finite",finite)
    print("after learning (extra slack / stated gamma)",paid,target_paid)


def action_spaces():
    """Invariant densities, tilt, labels, rational matching and contractions."""
    from fractions import Fraction as Q
    from math import factorial
    from itertools import product


    def exp_bounds(x,n=20):
        assert 0<=x<=1
        lo=sum(x**i/Q(factorial(i)) for i in range(n+1))
        return lo,lo+x**(n+1)/factorial(n+1)/(1-x/(n+2))
    el,eu=exp_bounds(Q(1))
    al,au=exp_bounds(Q(1,2))
    rlo,rhi=1/au,1/al
    p0,p1=1-rhi,1-rlo
    assert 0<p0<p1<Q(1,2)
    def gap(p):return 2*p*(1-p)
    assert Q(47730243708,10**11)<gap(p0)<gap(p1)<Q(47730243709,10**11)
    # Polynomial identity after multiplying the classical profile by (1-p)/2.
    # Independent coefficient extraction in Q[p,q].  The completed square proves
    # the entire maximum, including endpoints, without sampling stationary points.
    def add(*args):
        out={}
        for f in args:
            for ij,c0 in f.items():
                out[ij]=out.get(ij,0)+c0
        return {k:v for k,v in out.items() if v}
    def mul(f,g):
        return add(*({(i+k,j+h):v*w} for (i,j),v in f.items() for (k,h),w in g.items()))
    def sub(f,g):return add(f,{k:-v for k,v in g.items()})
    one={(0,0):1}
    P={(1,0):1}
    X={(0,1):1}
    lhs=mul(sub(one,X),add(mul(sub(one,add(P,P)),P),mul(P,X)))
    rhs=mul(P,sub(mul(sub(one,P),sub(one,P)),mul(sub(X,P),sub(X,P))))
    assert lhs==rhs
    for R,goal in [(Q(56,100),Q(46,100)),(Q(60,100),Q(45,100))]:
        assert (1/exp_bounds(R)[1]-1/el)/(1-R)>goal
    p=1-(1-Q(1,2000))**1000
    assert p1<p<Q(1,2) and gap(p)<Q(4774,10000)
    print("PASS two-head invariant-density family 0.47730243708 < limit < 0.47730243709")

    # Tilt, scalar payoff and rank-zero noise budgets
    eps=Q(1,100000)
    assert (1-eps)*Q(41852,100000)>(1+eps)*Q(4185,10000)
    assert 2**2<=4 and 1/(2*(1-Q(1,4)))<=1
    assert Q(1,4)+Q(1,16)<Q(1,2)
    assert 1+(1+Q(1,4))**2 < 3
    assert 3*eps/10+eps/10<eps and eps/10<Q(1,4)
    # At rank zero a Bernoulli payoff can leave positive regret. Check
    # the scalar exponential budget using outward rational exponentials.
    a=Q(1,5)
    beta=Q(4185,10000)
    assert beta*(1+a)<=1
    for mu in (Q(i,12) for i in range(13)):
        # E exp(a mu - a Y - a^2 Y^2) for a Bernoulli(mu) payoff.
        upper=exp_bounds(a*mu)[1]*((1-mu)+mu/exp_bounds(a+a*a)[0])
        assert upper<=1
        if mu==Q(1,2):
            assert beta*mu>0 and beta*mu-1<0

    # Two equally weighted indices in dimension four have opposite
    # centered encodings. This makes L and sqrt(N) rational. Enumerate
    # each probe and both outcomes conditional on its full experiment.
    offsets=(Q(1,2),-Q(1,2),Q(1,2),-Q(1,2))
    law=[(Q(1,2),(4,0,0,0),Q(2,3)),
         (Q(1,3),(0,-2,1,0),Q(1,4)),
         (Q(1,6),(0,0,1,1),Q(3,5))]
    def dot(g):
        return sum(v*w for v,w in zip(g,offsets))
    def density(g):
        return 1+Q(sum(map(abs,g)),4)+abs(dot(g))/2
    norm=sum(prob*density(g) for prob,g,mu in law)
    assert sum(prob for prob,g,mu in law)==1 and norm<=3
    original=sum(prob*mu*dot(g) for prob,g,mu in law)
    tilted=Q(0)
    probe_mass=Q(0)
    for prob,g,mu in law:
        tilt=density(g)/norm
        for y,py in ((0,1-mu),(1,mu)):
            weight=eps*prob*tilt*py
            score=dot(g)*y/(eps*tilt)
            probe_mass+=weight
            tilted+=weight*score
            assert abs(score)<=4*3/eps
            assert score**2<=4*(3/eps)**2*y
    assert probe_mass==eps and tilted==original
    print("PASS noisy scalar and tilted probe examples")

    # Separate downward rounding of the two values before differencing.
    for grid in (3,8,25):
        delta=Q(1,grid)
        half=delta/2
        def rounded(x):
            return (x//half)*half
        for i,j in product(range(42),repeat=2):
            x,y=Q(i,41),Q(j,41)
            charge=2*(rounded(x)-rounded(y))
            assert abs(charge)<=2 and abs(charge-2*(x-y))<=delta
    print("PASS separate half-grid rounding")
    # Finite product score test. Check centering before the payoff.
    for n in [2,3,4]:
        for t in map(lambda i:Q(i,5),range(1,5)):
            for sel in product([0,1],repeat=n):
                # mean zero and cross moments by finite product sampling
                if not sum(sel):continue
                weights=[t**sum(s)*(1-t)**(n-sum(s)) for s in product([0,1],repeat=n)]
                scores=[sum(x*(b0-t)/(t*(1-t)) for x,b0 in zip(sel,s)) for s in product([0,1],repeat=n)]
                assert sum(weights)==1
                assert sum(w*s for w,s in zip(weights,scores))==0
                assert sum(w*s*s for w,s in zip(weights,scores))==sum(sel)/(t*(1-t))
    print("PASS finite score tests")

    # Quadratic lower bound
    alpha=Q(201,500)
    eta=Q(1,100)
    assert (2*Q(1,4))**2==Q(1,4)  # denominator after rationalizing
    assert 2*Q(4,100000)<Q(1,50)**2
    good=Q(15,16)
    learn=Q(1,16)+Q(14,16)*(Q(1,4)+Q(1,50))
    assert alpha*(1-eta)*good-(1-eta)*learn-eta>Q(1,20)
    assert (Q(1,20)-Q(1,40))/(1-Q(1,40))>Q(1,40)
    # Base signal, cutoff and concentration
    def derivative(f):return [i*x for i,x in enumerate(f)][1:]
    cut=[0,0,0,10,-15,6]
    assert cut[0]==0 and sum(cut)==1
    first=derivative(cut)
    second=derivative(first)
    assert first==[0,0,30,-60,30] and second==[0,60,-180,120]
    assert not (first[0] or second[0] or sum(first) or sum(second))
    assert 30*Q(1,4)**2<=2 and 60*Q(1,4)<16
    assert 2*2==4 and 4*16==64
    assert 2*4*2+Q(1,2)*4*2+Q(1,2)*64*4==148<400
    assert Q(200,4000)==Q(1,20) and Q(1,4)+Q(1,20)==Q(3,10)
    assert (1-Q(3,10))/2>Q(1,4)
    # d0=10, beta=2/5 is already a strict example below 0.402.
    beta=Q(2,5)
    d0=10
    L=10**6
    lam=Q(200,L)
    assert d0>=4/beta and L>=4000*d0*d0/beta
    assert (Q(1,d0)+lam*d0*d0)/(1+lam*d0*d0)<beta<Q(201,500)
    for D0 in [3,4,5,7,11,100]:
        for num in range(D0+1):
            y=Q(num,D0)
            assert 0<=y*(1-y)<=Q(1,4)
        # all coarse vertices of matching instance for the small cases
        if D0<=5:
            for x in product(range(2),repeat=2*D0):
                g=sum(x[i]*(1-x[D0+i]) for i in range(D0))
                s=Q(sum(x[:D0])*(D0-sum(x[D0:])),D0)
                assert 0<=g<=D0 and 0<=s<=D0
                if sum(x[:D0])==1 and sum(x[D0:])==D0-1:assert s==Q(1,D0)
    print("PASS quadratic lower bound, base calibration and small hidden matching models")

    # Independent exhaustive finite controls. Use the two smallest rank-two
    # examples (uniform and with one parallel pair), both padded by two dummies.
    from itertools import combinations, permutations
    real=(0,1,2)
    bits=(1,2,4)
    masks=range(8)
    def mask(A):return sum(1<<j for j in A if j<3)
    def subs(M):return [S for S in masks if (S&M)==S]
    tables=[f for f in product([0,1],repeat=8)
            if all(f[i]+f[j]>=f[i|j]+f[i&j] for i in masks for j in masks)]
    assert len(tables)==44
    def bern(S,M,t):
        i=bin(S).count('1')
        return t**i*(1-t)**(bin(M).count('1')-i)
    def thin(f,M,t):
        return sum(f[S]*bern(S,M,t) for S in subs(M))
    def derv(f,j,M,t):
        B=M&~j
        return sum((f[S|j]-f[S])*bern(S,B,t) for S in subs(B))
    def build_pairs(parallel):
        bases=[A for A in combinations(range(5),2) if not (parallel and (0 in A and 1 in A))]
        pairs={}
        for A in bases:
            for C in bases:
                cand=[rows for rows in permutations(A) if all(
                     tuple(sorted((set(A)-{i})|{j})) in bases for i,j in zip(rows,C))]
                assert cand
                rows=cand[0]
                assert set(rows)==set(A)
                assert all(j==i for i,j in zip(rows,C) if j in A)
                for j in A:
                    assert sum(i!=j for i in rows)==1
                pairs[A,C]=list(zip(rows,C))
        return bases,pairs
    tests=0
    for parallel in (False,True):
        bases,pairs=build_pairs(parallel)
        cols=[sum(j in C for C in bases) for j in real]
        for f in tables:
            t=Q(2,3)
            F=[thin(f,M,t) for M in masks]
            D=[[derv(f,j,M,t) for j in bits] for M in masks]
            for M in masks:
                assert t*sum(max(0,D[M][j]) for j in real if (1<<j)&M)<=F[M]
                assert sum((1-t if (1<<j)&M else 1)*max(0,-D[M][j]) for j in real)<=F[M]
                for A in subs(M):
                    assert f[A]<=4*thin(f,M,Q(1,2))
            for A in bases:
                R=mask(A)
                for M in masks:
                    if R&~M:continue
                    for protected in (False, True):
                        # Acceptance is fixed conditional on initial state.
                        # Test both the full rule and a measured rule with all columns active.
                        accept=[1-t if protected and (R&(1<<j)) else Q(1) for j in real]
                        gp=Q(0)
                        for C in bases:
                            for i,j in pairs[A,C]:
                                V=R&~(1<<i)
                                gp+=F[V]-F[R]
                                if j<3:
                                    gp+=accept[j]*(F[V|(1<<j)]-F[V])
                        wp=sum(cols[j]*(F[M|(1<<j)]-F[M]) for j in real)
                        # one-step exchange generator inequality,
                        # multiplied by the number of list bases
                        assert wp<=gp+len(bases)*(F[R]+t/(1-t)*F[M])
                        tests+=1
    print("PASS",len(tables),"binary submodular tables on three elements,",tests,"generator controls")

    # Contraction bound. Identity as a polynomial in h and exact product replays.
    for h in range(2,101):
        assert (1-Q(2,h))*h*(h-1)==(h-1)*(h-2)
        prod=Q(1)
        for r in range(h,0,-1):
            assert prod==Q(r*(r-1),h*(h-1))
            prod*=1-Q(2,r)
    for f in tables:
        for A,B in product(masks,repeat=2):
            if bin(A).count('1')!=bin(B).count('1'):continue
            cols=[j for j in bits if B&j and not A&j]
            rows=[j for j in bits if A&j and not B&j]
            for perm in permutations(rows):
                gain=sum(f[(A&~i)|j]-f[A] for i,j in zip(perm,cols))
                assert gain>=f[A|B]-2*f[A]+f[A&B]>=-2*f[A]
    assert Q(1,4)+Q(1,20)+Q(1,2)<1
    print("PASS rank product and signed diagonal exchange controls")

    # A joint prefix transformation on a partition matroid. All prescribed
    # prefixes, all independent comparators and all binary three-element
    # tables (the fourth real element is ignored in the reward).
    base=(0,2,3)
    def legal(S):return len(S)<=3 and not {0,1}<=S
    def transform(O,prefix):
        A=set(O)|set(range(4,7-len(O)))
        for j in prefix:
            cols=sorted(set(base)-A)
            rows=sorted(A-set(base))
            if j in cols:
                match=next(dict(zip(cols,perm)) for perm in permutations(rows)
                           if all(legal((A-{r})|{c}) for c,r in zip(cols,perm)))
                A=(A-{match[j]})|{j}
        assert legal(A) and set(prefix)<=A and len(A)==3
        return {j for j in A if j<4}
    nchecks=0
    for r in range(4):
        for size in range(4):
            for O in combinations(range(4),size):
                if not legal(set(O)):continue
                played=[transform(O,P) for P in permutations(base,3-r)]
                assert all(3-r<=len(S)<=3 and legal(S) for S in played)
                for f in tables:
                    assert 6*sum(f[mask(S)] for S in played)>=len(played)*r*(r-1)*f[mask(O)]
                    nchecks+=1
    assert nchecks==2112
    print("PASS private-prefix checks",nchecks)


def retirement():
    """Check group hits and event counts on short trees with a two-play cutoff."""
    from fractions import Fraction as F
    from itertools import combinations, product

    pi, b, c = F(1, 1024), F(1, 32), F(30, 32)
    assert c*c/(b*(1-b)) < 34
    assert F(1, 16) + F(68, 1024) + F(1, 10) < F(1, 4)
    assert 116*pi < F(1, 8) and F(20*2, 3*1024) > F(1, 100)+F(1, 2**20)
    assert F(".402")*(b+3*c/4-F(1, 8))-(b+c/8) > F(3, 100)
    assert (F(3, 20)-F(1, 15))**2 > F(17*16, 15*4096)
    assert (F(1, 10)-F(1, 15))**2 > F(17*16, 15*65536)
    assert (b+3*c/5)/4 > b+c/10 and (b+3*c/4-F(1, 8))/4 > b+c/8
    assert F(".402")*(b+3*c/5)-(b+3*c/20) > F(3, 100)
    assert F(".4185")*F(100001, 100000) < F(".41851") < F(".41851765740167408")
    for k in (1, 2):
        d, cap = 2*k, 2
        groups = [set(range(2*g, 2*g+2)) for g in range(k)]
        choices = [set(x) for a in range(k+1) for x in combinations(range(d), a)]
        for active_bits in product(range(2), repeat=d):
            live = {i for i in range(d) if active_bits[i]}
            for z in product(range(2), repeat=d):
                marked = {i for i in range(d) if z[i]}
                hits = live & marked
                empty = sum(not (group & hits) for group in groups)
                events = {i for group in groups for i in group & live
                          if not ((hits-{i}) & group)}
                assert len(events-marked) >= 2*empty-(d-len(live))
                assert len(events & marked) <= k
                for S in choices:
                    old = sum(bool(group & S & hits) for group in groups)
                    for i in range(d):
                        toggled = (marked ^ {i}) & live
                        new = sum(bool(group & S & toggled) for group in groups)
                        assert abs(new-old) <= int(i in S & live)
        # All first plays and both responses to their observed bit.
        for first, zero, one in product(choices, repeat=3):
            for bit in (0, 1):
                plays = [first, one if bit else zero, first]
                for z in product(range(2), repeat=d):
                    counts = [0]*d
                    selected = 0
                    for S in plays:
                        for i in S:
                            selected += z[i]*int(counts[i]<cap)
                            counts[i] += 1
                    assert selected <= cap*sum(z)
                    assert cap*sum(v>=cap for v in counts) <= k*len(plays)
    print("PASS group hit tests and retirement counts")


def rank_confidence():
    """Enumerate the cut experiment and change of law on small instances."""
    from fractions import Fraction as F
    from itertools import product
    from math import comb

    b, c = F(1, 32), F(30, 32)
    assert 1 / (b * (1-b)) < 34 and 4*34 < 256
    assert F(128, 2**20) < F(1, 64)**2
    assert F(1, 4) + F(1, 128) + F(2, 256) == F(17, 64)
    assert F(".402")*(1-b)-b-c*F(17, 64) > F(3, 100)
    assert F(3973, 128000) > F(3, 100) == F(1, 200)+F(1, 40)
    assert F(".402")*(1-b-F(1, 8))-F(17, 64) > F(1, 16)
    assert 32*34*4 == 4352 and 32*2 == 64

    # One play on a uniform matroid. Average over intersection sizes.
    for n in range(2, 13):
        for k in range(1, n+1):
            a = min(k, n//2)
            p = F(a*(n-a), n*(n-1))
            assert max(F(s*(n-s), n*(n-1)) for s in range(k+1)) == p
            assert min(F(a, n), F(n-a, n)) >= p
            for size in range(1, n):
                total = sum(F(comb(size, h)*comb(n-size, a-h), comb(n, a))
                            * F(h, size) * (1-F(a-h, n-size))
                            for h in range(max(0, a+size-n), min(size, a)+1))
                assert total == p

    # Each atom stores its mass, the observed bit and the comparator bit.
    def reweight(atoms, p0):
        p = sum(w*y for w,y,_ in atoms)
        assert sum(w*v for w,_,v in atoms) == 1-b
        assert p == p0 == 0 or b <= p <= 1-b
        ref = []
        for w,y,v in atoms:
            ratio = p0/p if y else (1-p0)/(1-p)
            ref.append((w*ratio,y,v))
        assert sum(w for w,_,_ in ref) == 1
        assert sum(w*y for w,y,_ in ref) == p0
        assert abs(sum(w*v for w,_,v in ref)-(1-b)) <= abs(p-p0)
        return p

    for m in range(1, 5):
        signs = list(product(range(2), repeat=m))
        for S in range(1 << (2*m)):
            size = bin(S).count("1")
            z = F(size, 2*m)
            p0 = b*bool(S) + c*z*(1-z)
            assert p0 <= F(17, 64)
            prob, diffs = {}, {}
            for theta in signs:
                A = [(S >> (2*i+t)) & 1 for i,t in enumerate(theta)]
                B = [(S >> (2*i+1-t)) & 1 for i,t in enumerate(theta)]
                diffs[theta] = [a-bad for a,bad in zip(A,B)]
                D = sum(diffs[theta])
                atoms = [(b, int(bool(S)), 1), (b, 0, 0)]
                atoms.extend((c/(m*m), a*(1-bad), 1) for a in A for bad in B)
                p = reweight(atoms, p0)
                assert p == p0 + c*(F(D, 2*m) + F(D*D, 4*m*m))
                assert abs(p-p0) <= F(abs(D), m)
                prob[theta] = p
            assert sum((p-p0)**2 for p in prob.values()) <= F(len(signs), m)
            for theta in signs:
                for i in range(m):
                    flip = theta[:i] + (1-theta[i],) + theta[i+1:]
                    assert abs(prob[theta]-prob[flip]) <= F(2, m)
                    assert diffs[theta][i] == -diffs[flip][i]
                    assert all(diffs[theta][j] == diffs[flip][j]
                               for j in range(m) if i != j)

    # A sparse group experiment, including plays with repeated group membership.
    from itertools import combinations
    for k,m in ((1,16), (2,4), (3,3)):
        for a in range(k+1):
            for S in combinations(range(k*m+1), a):  # one unused extra
                p0 = b*bool(S)+c*F(sum(i<k*m for i in S), k*m)
                means = []
                for marks in product(range(m), repeat=k):
                    atoms = [(b, int(bool(S)), 1), (b, 0, 0)]
                    atoms.extend((c/k, int(g*m+j in S), 1) for g,j in enumerate(marks))
                    means.append(reweight(atoms, p0))
                assert sum(means) == p0*len(means)
                assert sum((p-p0)**2 for p in means) <= F(len(means), k*m)
                if m>=16:
                    assert p0 <= F(17, 64)
    print("PASS oriented cuts and reference feedback laws")


if __name__ == "__main__":
    from argparse import ArgumentParser
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--decimal", action="store_true", help="add the closed-cell check")
    options = parser.parse_args()
    print("Monotone rewards")
    monotone()
    print("General rewards on independent sets")
    independent_sets()
    print("Action spaces and lower bounds")
    action_spaces()
    rank_confidence()
    retirement()
    if options.decimal:
        print("Optional Decimal diagnostic")
        closed_cells()
    print("PASS All numerical enclosures and finite examples")
