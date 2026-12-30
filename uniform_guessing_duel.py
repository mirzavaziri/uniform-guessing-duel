#!/usr/bin/env python3
"""Ladder duels against a uniform hidden level, and the solo problem against nature: checks.

A level T is uniform on [0, 1]. A ladder is a list of k points; its score at T is its largest point
not above T (0 if none).
  * The duel: two players commit to ladders, the higher score wins (+1), a tie pays 0.
  * Alone against nature: n rounds and q pages; each round that scores uses a page.
Every claim below is recomputed and printed as PASS or FAIL. Python 3.8+, standard library only
(decimal for the candidate's linear system, floats elsewhere).

    python3 uniform_guessing_duel.py          # all checks
    python3 uniform_guessing_duel.py --quick  # coarser grids, shorter iterations
"""
import math
import random
import sys
import time
from decimal import Decimal, getcontext

T0 = time.time()
RESULTS = []


def check(name, ok, detail=''):
    RESULTS.append(bool(ok))
    print(('PASS' if ok else 'FAIL') + '  ' + name + (('   [' + detail + ']') if detail else ''), flush=True)


def section(title):
    print('\n== ' + title + '  (%.1f s)' % (time.time() - T0), flush=True)


# ---------------------------------------------------------------- pure ladders

def score(ladder, T):
    s = 0.0
    for x in ladder:
        if x <= T and x > s:
            s = x
    return s


def duel(a, b):
    """Exact expected payoff of pure ladder a against pure ladder b (piecewise constant in T)."""
    cuts = sorted(set([0.0, 1.0] + [x for x in a + b if 0 < x < 1]))
    v = 0.0
    for lo, hi in zip(cuts, cuts[1:]):
        t = (lo + hi) / 2
        sa, sb = score(a, t), score(b, t)
        v += (1 if sa > sb else -1 if sa < sb else 0) * (hi - lo)
    return v


def nature_value(ladder):
    """Expected score against nature: sum x_j (x_{j+1} - x_j), x_{k+1} = 1."""
    x = sorted(ladder) + [1.0]
    return sum(x[j] * (x[j + 1] - x[j]) for j in range(len(x) - 1))


# ---------------------------------------------------------------- k = 1: the closed-form equilibrium

def F1(p):
    return (1 - p) ** -0.5 - 1 if p < 0.75 else 1.0


def intF1(x):
    """int_0^x F1."""
    if x <= 0.75:
        return 2 * (1 - math.sqrt(1 - x)) - x
    return intF1(0.75) + (x - 0.75)


def payoff_k1_formula(s):
    return -intF1(s) - 2 * (intF1(1) - intF1(s)) + (1 - s) * (1 + 2 * F1(s))


def payoff_k1_direct(s, m=2000):
    """Average over U of the exact pure duel payoff of the point s against P = 1 - (1+U)^-2,
    split at the crossing P(U) = s and integrated by Gauss-Legendre on each smooth piece."""
    def pay(p):
        return (p - s) - (1 - p) if s < p else -(s - p) + (1 - s)
    cuts = [0.0, 1.0]
    if s < 0.75:
        cuts.insert(1, (1 - s) ** -0.5 - 1)
    return gauss(lambda U: pay(1 - (1 + U) ** -2), cuts, m)


GL5 = [(-0.9061798459386640, 0.2369268850561891), (-0.5384693101056831, 0.4786286704993665),
       (0.0, 0.5688888888888889), (0.5384693101056831, 0.4786286704993665), (0.9061798459386640, 0.2369268850561891)]


def gauss(f, cuts, m):
    v = 0.0
    for lo, hi in zip(cuts, cuts[1:]):
        h = (hi - lo) / m
        for i in range(m):
            c = lo + (i + 0.5) * h
            for t, w in GL5:
                v += w * h / 2 * f(c + t * h / 2)
    return v


# ---------------------------------------------------------------- the candidate for general k

getcontext().prec = 50
E1 = Decimal(-1).exp()       # e^-1


def dpow(U, r):
    return Decimal(1) if r == 0 else U ** r


def lower_gamma(m, U):
    """int_0^U s^m e^-s ds = m! (1 - e^-U sum_{r<=m} U^r / r!) (Decimal)."""
    eU = (-U).exp()
    s = sum(dpow(U, r) / math.factorial(r) for r in range(m + 1))
    return math.factorial(m) * (1 - eU * s)


def solve_candidate(k):
    """Unknowns X_2..X_{k+1}; w_j(U) = e^-U sum_{i=0}^{k-j} X_{j+i} U^i/i! (j >= 2),
    (1+U)^2 w_1 = 1 + 2 int_0^U (1+s) w_2(s) ds; abutting conditions w_1(1) = X_2, w_j(1) = X_{j+1}."""
    if k == 1:
        return {}
    one = Decimal(1)
    n = k                        # unknowns X_2..X_{k+1} -> columns 0..k-1
    A = [[Decimal(0)] * n for _ in range(n)]
    rhs = [Decimal(0)] * n
    # w_1(1) - X_2 = 0:  (1 + 2 sum_i X_{2+i}/i! (g(i,1) + g(i+1,1))) / 4 - X_2 = 0
    for i in range(0, k - 1):
        A[0][i] += 2 * (lower_gamma(i, one) + lower_gamma(i + 1, one)) / math.factorial(i) / 4
    A[0][0] -= 1
    rhs[0] = -one / 4
    for j in range(2, k + 1):
        r = j - 1
        for i in range(0, k - j + 1):
            A[r][j + i - 2] += E1 / math.factorial(i)
        A[r][j + 1 - 2] -= 1
    X = gauss_solve(A, rhs)
    return {j: X[j - 2] for j in range(2, k + 2)}


def gauss_solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c and M[r][c] != 0:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]


def w_dec(k, X, j, U):
    U = Decimal(U)
    if j > k:
        return Decimal(0)
    if j == 1:
        if k == 1:
            return 1 / (1 + U) ** 2
        I = sum(X[2 + i] / math.factorial(i) * (lower_gamma(i, U) + lower_gamma(i + 1, U)) for i in range(0, k - 1))
        return (1 + 2 * I) / (1 + U) ** 2
    return (-U).exp() * sum(X[j + i] * dpow(U, i) / math.factorial(i) for i in range(0, k - j + 1))


class Candidate:
    """Float version of the candidate: u_j = 1 - w_j, tabulated, with inverses g_j."""

    def __init__(self, k, X, N=4000):
        self.k = k
        self.N = N
        Xf = {j: float(v) for j, v in X.items()}
        self.tab = []
        for j in range(1, k + 1):
            col = [1 - self._w(k, Xf, j, i / N) for i in range(N + 1)]
            self.tab.append(col)
        self.b = [0.0] + [c[-1] for c in self.tab]

    @staticmethod
    def _w(k, X, j, U):
        if j == 1:
            if k == 1:
                return 1 / (1 + U) ** 2
            I = 0.0
            eU = math.exp(-U)
            for i in range(0, k - 1):
                g0 = math.factorial(i) * (1 - eU * sum(U ** r / math.factorial(r) for r in range(i + 1)))
                g1 = math.factorial(i + 1) * (1 - eU * sum(U ** r / math.factorial(r) for r in range(i + 2)))
                I += X[2 + i] / math.factorial(i) * (g0 + g1)
            return (1 + 2 * I) / (1 + U) ** 2
        return math.exp(-U) * sum(X[j + i] * U ** i / math.factorial(i) for i in range(0, k - j + 1))

    def G(self, j, v):
        """measure{U : u_j(U) < v} (j = 0: u_0 = 0)."""
        if j == 0:
            return 1.0 if v > 0 else 0.0
        col = self.tab[j - 1]
        if v <= col[0]:
            return 0.0
        if v >= col[-1]:
            return 1.0
        lo, hi = 0, self.N
        while hi - lo > 1:
            m = (lo + hi) // 2
            if col[m] < v:
                lo = m
            else:
                hi = m
        a, b = col[lo], col[hi]
        return (lo + (v - a) / (b - a)) / self.N

    def block(self, T):
        for j in range(1, self.k + 1):
            if T < self.b[j]:
                return j
        return self.k + 1

    def gfun(self, T, v):
        """P(R(T) < v) - P(R(T) > v), R(T) the candidate's score at level T, for 0 <= v <= T."""
        j = self.block(T)
        if j == self.k + 1:
            if v == 0:
                return -1.0
            less = self.G(self.k, v)
            return 2 * less - 1
        tau = self.G(j, T)
        if v == 0:
            return -(tau if j == 1 else 1.0)
        less = min(tau, self.G(j, v)) + max(0.0, self.G(j - 1, v) - tau)
        return 2 * less - 1


def best_deviation(C, N):
    """Largest payoff of a pure ladder (k points on the grid i/N) against the candidate, by dynamic
    programming over chains: Pi(s) = sum_{i=0}^{k} Phi(s_i, s_{i+1}), s_0 = 0, s_{k+1} = 1,
    Phi(v, t) = int_v^t gfun(T, v) dT (Simpson on every grid cell)."""
    k = C.k
    xs = [i / N for i in range(N + 1)]
    h = 1.0 / N
    cum = []                         # cum[a][b] = Phi(x_a, x_b), b >= a
    for a in range(N + 1):
        v = xs[a]
        row = [0.0] * (N + 1)
        acc = 0.0
        prev = C.gfun(xs[a], v)
        for b in range(a + 1, N + 1):
            mid = C.gfun(xs[b] - h / 2, v)
            cur = C.gfun(xs[b], v)
            acc += h / 6 * (prev + 4 * mid + cur)
            row[b] = acc
            prev = cur
        cum.append(row)
    # best[a] = best value of Phi(s_i, s_{i+1}) + ... + Phi(s_k, 1) with s_i = x_a, for i = k down to 1
    best = [cum[a][N] for a in range(N + 1)]
    for _ in range(k - 1):
        nb = [0.0] * (N + 1)
        run = -1e9
        for a in range(N, -1, -1):
            # max over b >= a of cum[a][b] + best[b]
            ra = cum[a]
            m = -1e9
            for b in range(a, N + 1):
                t = ra[b] + best[b]
                if t > m:
                    m = t
            nb[a] = m
        best = nb
    return max(cum[0][a] + best[a] for a in range(N + 1))


def versus_candidate(C, ladder, U_steps=2000):
    """Payoff of a pure ladder against the candidate, averaged over U (midpoint rule) with the exact duel."""
    v = 0.0
    for i in range(U_steps):
        U = (i + 0.5) / U_steps
        f = U * C.N
        a = min(C.N - 1, int(f))
        w = f - a
        opp = [col[a] + (col[a + 1] - col[a]) * w for col in C.tab]
        v += duel(ladder, opp)
    return v / U_steps


# ---------------------------------------------------------------- the solo problem

def sigma_rec(k, n, Q):
    a = k / (2 * (k + 1))
    s = [[0.0] * (n + 1)] + [[1.0] + [0.0] * n for _ in range(Q)]
    for m in range(1, n + 1):
        for q in range(1, Q + 1):
            p, pq = s[q][m - 1], s[q - 1][m - 1]
            s[q][m] = p - a * (p * p - pq * pq)
    return s


def W_rec(k, n, q):
    a = k / (2 * (k + 1))
    s = sigma_rec(k, n, q)
    return sum(a * s[q][m - 1] ** 2 for m in range(1, n + 1))


def one_round_grid(k, c, N):
    """max over grid ladders 0 < x_1 <= ... <= x_k <= 1 (x = i/N) of sum (x_j - 1 + c)(x_{j+1} - x_j)."""
    xs = [i / N for i in range(1, N + 1)]
    f = [(x - 1 + c) * (1 - x) for x in xs]
    for _ in range(k - 1):
        nf = [0.0] * N
        for a in range(N - 1, -1, -1):
            x = xs[a]
            nf[a] = max((x - 1 + c) * (xs[b] - x) + f[b] for b in range(a, N))
        f = nf
    return max(f)


def W_grid(k, n, Q, N):
    W = [[0.0] * (Q + 1) for _ in range(n + 1)]
    for m in range(1, n + 1):
        for q in range(1, Q + 1):
            c = 1 - (W[m - 1][q] - W[m - 1][q - 1])
            W[m][q] = W[m - 1][q] + one_round_grid(k, c, N)
    return W


def y_seq(Q):
    y = [0.0]
    for _ in range(Q):
        y.append((1 + math.sqrt(1 + 4 * y[-1] ** 2)) / 2)
    return y


# ================================================================ checks

def main(quick):
    rnd = random.Random(2026)
    section('The duel, k = 1: the law P = 1 - (1+U)^-2 on [0, 3/4]')
    ok = all(abs(2 * (1 - p) * 0.5 * (1 - p) ** -1.5 - (1 + F1(p))) < 1e-12 for p in [i / 1000 for i in range(750)])
    check('F(p) = (1-p)^(-1/2) - 1, f(p) = (1/2)(1-p)^(-3/2), and 2(1-p) f(p) = 1 + F(p) on [0, 3/4)', ok)
    check('F(3/4) = 1 and P = 1 - (1+U)^-2 has distribution function F', abs(((1 - 0.75) ** -0.5 - 1) - 1) < 1e-15 and
          all(abs(F1(1 - (1 + U) ** -2) - U) < 1e-12 for U in [i / 100 for i in range(100)]))
    grid = [i / 200 for i in range(1, 201)]
    err_formula = max(abs(payoff_k1_formula(s) - (0 if s <= 0.75 else -2 * (s - 0.75))) for s in grid)
    check('the formula for Pi(s) gives 0 for s <= 3/4 and -2(s - 3/4) beyond', err_formula < 1e-12, 'max error %.1e' % err_formula)
    m = 200 if quick else 800
    err_direct = max(abs(payoff_k1_direct(s, m) - (0 if s <= 0.75 else -2 * (s - 0.75))) for s in grid[::5])
    check('direct integration of the duel payoff against the law agrees', err_direct < 1e-9, 'max error %.1e' % err_direct)
    check('limit s -> 0: 1 - 2 int_0^1 F = 1 - 2(1/4 + 1/4) = 0', abs(1 - 2 * intF1(1)) < 1e-15)

    section('No pure equilibrium: shifting a ladder up beats it')
    ok = True
    for k in range(1, 6):
        L = [j / (k + 1) for j in range(1, k + 1)]
        for eps in (0.01, 0.001):
            if duel([x + eps for x in L], L) <= 0:
                ok = False
        for _ in range(200):
            P = sorted(rnd.uniform(0.01, 0.95) for _ in range(k))
            if duel([x + 1e-3 for x in P], P) <= 0:
                ok = False
    check('the shifted copy of j/(k+1) and of random pure ladders (top point below 1) wins, k <= 5', ok)
    L = [1 / 3, 2 / 3]
    v = duel([x + 0.001 for x in L], L)
    check('k = 2, shift e = 0.001 of (1/3, 2/3): payoff k/(k+1) - 2k e = 2/3 - 0.004', abs(v - (2 / 3 - 0.004)) < 1e-12, '%.6f' % v)

    section('The candidate for general k: linear system, support ends')
    CAND = {}
    KMAX = 5 if quick else 7
    for k in range(1, KMAX + 1):
        X = solve_candidate(k)
        b = [1 - (w_dec(k, X, j, 1)) for j in range(1, k + 1)]
        CAND[k] = (X, b)
        want = Decimal(1) - Decimal(1) / (2 * (k + 1))
        check('k = %d: the support ends at b_k = 1 - 1/(2(k+1)) = %s' % (k, str(want.normalize())[:8]),
              abs(b[-1] - want) < Decimal(10) ** -40, 'b = %s' % [round(float(x), 5) for x in b])
    X, b = CAND[2]
    check('k = 2: b = (1 - e/6, 5/6)', abs(b[0] - (1 - Decimal(1).exp() / 6)) < Decimal(10) ** -40 and
          abs(b[1] - Decimal(5) / 6) < Decimal(10) ** -40)
    for k, ref in ((3, [0.41615, 0.66021, 0.875]), (4, [0.33334, 0.53292, 0.72817, 0.9])):
        got = [float(x) for x in CAND[k][1]]
        check('k = %d: b = %s (to 5 decimals)' % (k, ref), all(round(g, 5) == r for g, r in zip(got, ref)),
              str([round(g, 6) for g in got]))
    GAME_B = {1: [0.75], 2: [0.5469530285901592, 0.8333333333333334],
              3: [0.4161532161910494, 0.6602147714426193, 0.875],
              4: [0.333343436044411, 0.5329225729528395, 0.7281718171540955, 0.9],
              5: [0.277782959163942, 0.4444528633703425, 0.6107688107940329, 0.7734765142950796, 0.9166666666666666]}
    check("the game's tabulated support ends for k = 1..5 agree (1e-9)",
          all(abs(float(CAND[k][1][j]) - GAME_B[k][j]) < 1e-9 for k in range(1, 6) for j in range(k)))
    ok_mono, ok_abut = True, True
    for k in range(1, KMAX + 1):
        X, b = CAND[k]
        for j in range(1, k + 1):
            vals = [float(w_dec(k, X, j, Decimal(i) / 200)) for i in range(201)]
            if any(vals[i + 1] >= vals[i] for i in range(200)) or not (0 < vals[-1] <= vals[0] <= 1):
                ok_mono = False
            if j < k and abs(w_dec(k, X, j, 1) - w_dec(k, X, j + 1, 0)) > Decimal(10) ** -40:
                ok_abut = False
        if abs(w_dec(k, X, 1, 0) - 1) > Decimal(10) ** -40:
            ok_abut = False
    check('every w_j is strictly decreasing on [0, 1] (each u_j a genuine increasing curve), k <= %d' % KMAX, ok_mono)
    check('w_1(0) = 1 and the ranges abut: w_j(1) = w_{j+1}(0), k <= %d' % KMAX, ok_abut)
    ok = True
    for k in range(2, KMAX + 1):
        X, b = CAND[k]
        hh = Decimal(10) ** -12
        for U in (Decimal('0.1'), Decimal('0.5'), Decimal('0.9')):
            d = [(w_dec(k, X, j, U + hh) - w_dec(k, X, j, U - hh)) / (2 * hh) for j in range(1, k + 1)]
            w = [w_dec(k, X, j, U) for j in range(1, k + 2)]
            if abs(d[0] + 2 * (w[0] - w[1]) / (1 + U)) > Decimal(10) ** -15:
                ok = False
            for j in range(2, k + 1):
                if abs(d[j - 1] - (w[j] - w[j - 1])) > Decimal(10) ** -15:
                    ok = False
    check('the curves solve w_j\' = w_{j+1} - w_j (j >= 2) and w_1\' = -2(w_1 - w_2)/(1+U)', ok)

    section('The conjecture, numerically: the best pure deviation against the candidate on a grid')
    meshes = [200] if quick else [200, 400, 800]
    ks = [1, 2, 3] if quick else [1, 2, 3, 4, 5]
    gains = {}
    for k in ks:
        C = Candidate(k, CAND[k][0], 2000 if quick else 4000)
        row = []
        for N in meshes:
            t = time.time()
            row.append(best_deviation(C, N))
        gains[k] = row
        check('k = %d: largest gain of a pure ladder on the grid of mesh %s is below 1e-4' % (k, ', '.join('1/%d' % N for N in meshes)),
              all(g < 1e-4 for g in row) and all(g > -1e-6 for g in row), ', '.join('%.2e' % g for g in row))
    if len(meshes) > 1:
        print('INFO  gain at mesh 1/200 over gain at mesh 1/800, k = %s: %s' % (ks, ', '.join(
            '%.1f' % (gains[k][0] / gains[k][-1]) if gains[k][-1] > 0 else 'n/a' for k in ks)))
    C2 = Candidate(2, CAND[2][0], 2000)
    on = [versus_candidate(C2, [C2.tab[0][i], C2.tab[1][i]]) for i in (400, 1000, 1600)]
    check('k = 2: ladders on the support of the candidate pay about 0 (direct average over U)',
          all(abs(v) < 2e-3 for v in on), ', '.join('%.1e' % v for v in on))
    check('k = 2: the equally spaced ladder (1/3, 2/3) loses against the candidate',
          versus_candidate(C2, [1 / 3, 2 / 3]) < 0, '%.4f' % versus_candidate(C2, [1 / 3, 2 / 3]))

    section('Alone against nature: one round')
    ok = True
    for k in range(1, 7):
        a = k / (2 * (k + 1))
        for c in (0.2, 0.5, 0.9, 1.0):
            opt = [1 - (k + 1 - j) / (k + 1) * c for j in range(1, k + 1)]
            S = lambda x: sum((x[j] - 1 + c) * ((x[j + 1] if j + 1 < k else 1) - x[j]) for j in range(k))
            if abs(S(opt) - a * c * c) > 1e-12:
                ok = False
            for _ in range(300):
                x = sorted(rnd.random() for _ in range(k))
                if S(x) > a * c * c + 1e-12:
                    ok = False
    check('S(x) <= a c^2 with a = k/(2(k+1)), equality at x_j = 1 - (k+1-j)c/(k+1); 300 random ladders each, k <= 6', ok)
    ok = all(abs(nature_value([j / (k + 1) for j in range(1, k + 1)]) - k / (2 * (k + 1))) < 1e-15 for k in range(1, 10))
    check('c = 1: the ladder j/(k+1) scores k/(2(k+1)), the fraction k/(k+1) of the informed 1/2', ok)

    section('Alone against nature: the recursion and the table for k = 3')
    TABLE = {1: ((0.3750, 0.3750), (0.3750, 0.3750), (0.3750, 0.3750)),
             2: ((0.5215, 0.5214), (0.7500, 0.7500), (0.7500, 0.7500)),
             3: ((0.6074, 0.6072), (0.9732, 0.9730), (1.1250, 1.1250)),
             4: ((0.6652, 0.6651), (1.1240, 1.1237), (1.3948, 1.3946))}
    Wg = W_grid(3, 4, 3, 60)
    for n in range(1, 5):
        rec = [round(W_rec(3, n, q), 4) for q in (1, 2, 3)]
        grd = [round(Wg[n][q], 4) for q in (1, 2, 3)]
        want_r = [TABLE[n][q - 1][0] for q in (1, 2, 3)]
        want_g = [TABLE[n][q - 1][1] for q in (1, 2, 3)]
        check('k = 3, n = %d: W(n, q) for q = 1, 2, 3, recursion %s / grid of mesh 1/60 %s' % (n, want_r, want_g),
              rec == want_r and grd == want_g, 'computed %s / %s' % (rec, grd))
    for k in ((2, 4) if quick else (2, 3, 4)):
        Wk = W_grid(k, 4, 3, 60)
        d = max(abs(W_rec(k, n, q) - Wk[n][q]) for n in range(1, 5) for q in (1, 2, 3))
        lower = all(Wk[n][q] <= W_rec(k, n, q) + 1e-12 for n in range(1, 5) for q in (1, 2, 3))
        check('k = %d: grid values lie below the recursion, by less than %s' % (k, '3e-4' if k == 3 else '5e-4'),
              lower and d < (3e-4 if k == 3 else 5e-4), 'max difference %.1e' % d)
    ok = True
    for k in range(1, 8):
        s = sigma_rec(k, 300, 6)
        for m in range(301):
            col = [s[q][m] for q in range(1, 7)]
            if not (0 < col[0] and all(col[i] <= col[i + 1] + 1e-15 for i in range(5)) and col[-1] <= 1):
                ok = False
        if not all(s[q][m] <= s[q][m - 1] + 1e-15 for q in range(1, 7) for m in range(1, 301)):
            ok = False
    check('0 < sigma_1(n) <= sigma_2(n) <= ... <= 1, nonincreasing in n (k <= 7, q <= 6, n <= 300)', ok)
    ok = True
    for k in (1, 2, 3):
        s = sigma_rec(k, 1, 3)
        for q in (1, 2, 3):
            # optimal ladder in the first round of a one-round game: c = sigma_q(0) = 1
            ok &= abs(one_round_grid(k, 1.0, 60) - k / (2 * (k + 1)) * 1.0) < 1e-12 if (60 % (k + 1) == 0) else True
    check('one round on the grid of mesh 1/60 attains a c^2 when the optimal ladder lies on the grid', ok)

    section('Alone against nature: asymptotics, the golden ratio')
    y = y_seq(5)
    check('y_1 = 1, y_2 = (1+sqrt 5)/2, y_3 = (1+sqrt(7+2 sqrt 5))/2 ~ 2.1935, y_4 ~ 2.7498, y_5 ~ 3.2949',
          abs(y[1] - 1) < 1e-15 and abs(y[2] - (1 + 5 ** 0.5) / 2) < 1e-15 and
          abs(y[3] - (1 + math.sqrt(7 + 2 * 5 ** 0.5)) / 2) < 1e-14 and
          [round(y[q], 4) for q in (3, 4, 5)] == [2.1935, 2.7498, 3.2949], str([round(v, 4) for v in y[1:]]))
    nmax = 20000 if quick else 200000
    s = sigma_rec(7, nmax, 5)
    a = 7 / 16
    vals = [round(a * nmax * s[q][nmax], 4) for q in range(1, 6)]
    if not quick:
        check('k = 7, n = 2*10^5: a n sigma_q(n) = 0.9999, 1.6179, 2.1934, 2.7496, 3.2946', vals == [0.9999, 1.6179, 2.1934, 2.7496, 3.2946],
              str(vals))
    else:
        check('k = 7, n = %d: a n sigma_q(n) within 0.01 of y_q' % nmax, all(abs(vals[q - 1] - y[q]) < 0.01 for q in range(1, 6)), str(vals))
    ok = True
    for k in (1, 2, 5):
        s = sigma_rec(k, nmax, 2)
        for j in range(1, k + 1):
            d1 = (k + 1 - j) / (k + 1) * s[1][nmax]
            d2 = (k + 1 - j) / (k + 1) * s[2][nmax]
            if abs(d2 / d1 - (1 + 5 ** 0.5) / 2) > (1e-3 if quick else 1e-4):
                ok = False
    check('the distance of each rung from 1 with two pages over that with one page tends to the golden ratio (k = 1, 2, 5)', ok)
    ok = True
    for k in (1, 3, 7):
        n = nmax
        W1 = sum(k / (2 * (k + 1)) * v * v for v in sigma_rec(k, n, 1)[1][:n])
        r = n * (1 - W1) / (2 * (1 + 1 / k))
        if abs(r - 1) > 2e-3:
            ok = False
        Wq = W_rec(k, n, 3)
        pred = 3 - 2 * (k + 1) / (k * n) * sum(y[1:4])
        if abs(Wq - pred) * n > 0.05:
            ok = False
    check('1 - W(n,1) = (2/n)(1 + 1/k)(1 + o(1)) and W(n,q) = q - 2(k+1)/(kn) sum y_i + o(1/n) (k = 1, 3, 7)', ok)
    Q = 200000 if quick else 2000000
    yq, q = 0.0, 0
    for q in range(1, Q + 1):
        yq = (1 + math.sqrt(1 + 4 * yq * yq)) / 2
    Cc = yq - Q / 2 - math.log(Q) / 4
    check('y_q - q/2 - (1/4) ln q at q = %d is %.4f (C = 0.3232...)' % (Q, Cc), round(Cc, 4) == 0.3232 if not quick else abs(Cc - 0.3232) < 2e-4)

    section("The game's own values")
    s = sigma_rec(2, 100000, 2)
    check('golden ratio: sigma_2(n)/sigma_1(n) for k = 2, n = 10^5, within 1e-4', abs(s[2][100000] / s[1][100000] - (1 + 5 ** 0.5) / 2) < 1e-4)
    sq = 0.6
    opt = [1 - (2 - j) / 3 * sq for j in range(2)]
    v = sum((opt[j] - 1 + sq) * ((opt[j + 1] if j + 1 < 2 else 1) - opt[j]) for j in range(2))
    check('season round with sigma = 0.6, k = 2: the optimal ladder is worth (2/6) 0.6^2', abs(v - 2 / 6 * 0.36) < 1e-12)

    print('\nNot rerun here: the races with a fixed number of rounds (matrix games on grids down to mesh 1/320), and '
          'the conjecture search at mesh 1/1600.')
    el = time.time() - T0
    print('\n%d checks, %d passed, %d failed, %.0f s' % (len(RESULTS), sum(RESULTS), len(RESULTS) - sum(RESULTS), el))
    return all(RESULTS)


if __name__ == '__main__':
    sys.exit(0 if main('--quick' in sys.argv) else 1)
