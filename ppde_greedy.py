"""
ppde_greedy.py -- Weighted greedy descent (WGD, plain and lazy) and Pareto frontier enumeration (PFE).

An objective is given by an `Evaluator`, which returns exact values G(S) and, for speed,
the values G(S minus {j}) for several j at once.  Evaluators are provided for
  * f_lambda(S) = mubar(S) + lambda * cbar(S)            (Problem PPdE, PFE, GSD),
  * F_theta(S)  = u1 max(a mubar, cbar) + u2 min(a mubar, cbar)  (OWA, heuristic WGD on F_theta),
    with a = 1 (normalization mubar) or a = kappa_k (normalization mubar_k of Section 'Scale').
"""

from fractions import Fraction
from math import gcd
import heapq
from ppde_core import popcount


class Evaluator:
    """Exact evaluator of an objective G(mubar, cbar) over subsets of I (bitmasks).

    combine(mu, c) -> G value; wbar: normalized costs (default: those of the Objective)."""

    def __init__(self, ob, combine, wbar=None):
        self.ob = ob
        self.combine = combine
        wbar = ob.wbar if wbar is None else [Fraction(w) for w in wbar]
        den = 1
        for w in wbar:
            den = den * w.denominator // gcd(den, w.denominator)
        self.w_int = [int(w * den) for w in wbar]       # wbar_j = w_int[j] / W, exactly
        self.W = den
        self.wbar = wbar
        self.n_eval = 0

    def cost_int(self, s):
        tot, j = 0, 0
        while s:
            if s & 1:
                tot += self.w_int[j]
            s >>= 1
            j += 1
        return tot

    def cbar(self, s):
        return Fraction(self.cost_int(s), self.W)

    def value(self, s):
        self.n_eval += 1
        return self.combine(self.ob.mubar(s), self.cbar(s))

    def values_removed(self, s, positions):
        """[G(S minus {j}) for j in positions], counted as len(positions) evaluations."""
        self.n_eval += len(positions)
        Ns = self.ob.N_remove_all(s, positions)
        size = popcount(s) - 1
        cS = self.cost_int(s)
        return [self.combine(self.ob.mubar_from_N(Nj, size), Fraction(cS - self.w_int[j], self.W))
                for Nj, j in zip(Ns, positions)]


def f_lambda_evaluator(ob, lam, wbar=None):
    lam = Fraction(lam)
    ev = Evaluator(ob, lambda mu, c: mu + lam * c, wbar)
    ev.lam = lam                     # enables the integer fast path of `wgd`
    return ev


def _f_lambda_keys(ev, s, positions):
    """Integer keys proportional to f_lambda(S minus {j}), j in positions (same positive factor
    for all j): N_j * W * lam_den + lam_num * (c(S) - w_j) * N0 * 2^(|S|-1).  Exact."""
    ob, lam = ev.ob, ev.lam
    ev.n_eval += len(positions)
    Ns = ob.N_remove_all(s, positions)
    cS = ev.cost_int(s)
    scale = lam.numerator * (ob.N0 << (popcount(s) - 1))
    a = ev.W * lam.denominator
    return [Nj * a + scale * (cS - ev.w_int[j]) for Nj, j in zip(Ns, positions)], Ns


def owa_evaluator(ob, theta, wbar=None, scale=1):
    """F_theta on (scale * mubar, cbar); scale = ob.mubar_k_scale(k) gives the normalization mubar_k.
    A positive rescaling of mubar keeps F_theta supermodular (Theorem 'choquet-positive')."""
    u1, u2, a = Fraction(theta[0]), Fraction(theta[1]), Fraction(scale)
    return Evaluator(ob, lambda mu, c: u1 * max(a * mu, c) + u2 * min(a * mu, c), wbar)


def _positions(s, p):
    return [j for j in range(p) if (s >> j) & 1]


def wgd(ev, k, start=None):
    """Plain WGD (Algorithm WGD): from I, remove the element whose removal degrades G the least,
    until |S| = k.  Ties are broken by the smallest position.  Returns (S, G(S))."""
    p = ev.ob.p
    s = ev.ob.inst.full if start is None else start
    val = None
    fast = hasattr(ev, "lam")
    while popcount(s) > k:
        pos = _positions(s, p)
        if fast:
            keys, Ns = _f_lambda_keys(ev, s, pos)
            best = min(range(len(pos)), key=lambda t: (keys[t], pos[t]))
            j = pos[best]
            val = ev.ob.mubar_from_N(Ns[best], popcount(s) - 1) + ev.lam * Fraction(ev.cost_int(s) - ev.w_int[j], ev.W)
        else:
            vals = ev.values_removed(s, pos)
            best = min(range(len(pos)), key=lambda t: (vals[t], pos[t]))
            val = vals[best]
        s &= ~(1 << pos[best])
    if val is None:
        val = ev.value(s)
    return s, val


def lazy_wgd(ev, k, start=None, batch=8):
    """Lazy WGD (Lemma lazy): a run of WGD (up to tie-breaking), with stale marginal increases
    delta_j = G(S minus j) - G(S) kept as lower bounds.  Requires G supermodular.
    The `batch` smallest stale bounds are refreshed together (one vectorized call); the smallest
    refreshed value is accepted as soon as it does not exceed the smallest remaining stale bound,
    which is exactly the test of the lemma.  Returns (S, G(S))."""
    p = ev.ob.p
    s = ev.ob.inst.full if start is None else start
    if popcount(s) <= k:
        return s, ev.value(s)
    gS = ev.value(s)
    pos = _positions(s, p)
    heap = [(v - gS, j) for v, j in zip(ev.values_removed(s, pos), pos)]
    heapq.heapify(heap)
    while popcount(s) > k:
        fresh = []                                   # (exact delta, j, G(S minus j))
        while True:
            take = [heapq.heappop(heap)[1] for _ in range(min(batch, len(heap)))]
            vals = ev.values_removed(s, take)
            fresh += [(v - gS, j, v) for v, j in zip(vals, take)]
            fresh.sort(key=lambda t: (t[0], t[1]))
            if not heap or fresh[0][0] <= heap[0][0]:
                break
        d, j, g_minus = fresh[0]
        for d2, j2, _ in fresh[1:]:
            heapq.heappush(heap, (d2, j2))           # exact now, a valid lower bound later
        s &= ~(1 << j)
        gS = g_minus
    return s, gS


def lambda_grid(lam_hat, L=20, ratio=Fraction(1, 1000)):
    """Geometric grid of L values in [ratio * lam_hat, lam_hat] (exact endpoints)."""
    lam_hat = Fraction(lam_hat)
    if L == 1:
        return [lam_hat]
    grid = []
    for j in range(L):
        if j == 0:
            grid.append(lam_hat * ratio)
        elif j == L - 1:
            grid.append(lam_hat)
        else:
            e = (L - 1 - j) / (L - 1)
            grid.append(lam_hat * Fraction(float(ratio) ** e))
    return grid


def non_dominated(points):
    """Elements of `points` (list of (s, mu, c)) not strictly dominated in (mu, c); duplicates of
    the same (mu, c) are kept once, with the smallest mask."""
    pts = sorted(points, key=lambda t: (t[1], t[2], t[0]))
    out, best_c = [], None
    for s, mu, c in pts:
        if best_c is None or c < best_c:
            out.append((s, mu, c))
            best_c = c
    return out


def pfe(ob, k, beta=Fraction(1, 2), L=20, ratio=Fraction(1, 1000), lazy=False,
        sweep=(Fraction(1, 1000), Fraction(100)), sweep_L=20, sweep_always=False):
    """Pareto Frontier Enumeration (Algorithm PFE).

    Guaranteed part: WGD on a geometric grid of L values in [ratio * lam_hat, lam_hat],
    lam_hat = beta * lambda* (Proposition 'pfe'), when lambda* > 0.
    Heuristic part (Section 'pipeline'): when lambda* = 0 (or if sweep_always), WGD with lambda = 0
    followed by a sweep over a geometric grid of sweep_L values in [sweep[0], sweep[1]], without
    guarantee; its outputs are still certified a posteriori by the anchored bounds.

    `lazy` selects lazy WGD (fewer evaluations) or plain WGD (vectorized, usually faster).
    Returns a dict with lambda_star, lam_hat, the guaranteed and heuristic grids, the WGD output
    for each lambda as (lambda, S, value, heuristic), the frontier P~ as a list of (S, mubar, cbar),
    and the number of evaluations."""
    lam_star = ob.lambda_star()
    runner = lazy_wgd if lazy else wgd
    n_eval = 0
    outputs = []
    if lam_star > 0:
        lam_hat = Fraction(beta) * lam_star
        grid = lambda_grid(lam_hat, L, ratio)
    else:
        lam_hat = Fraction(0)
        grid = [Fraction(0)]
    heur = []
    if lam_star == 0 or sweep_always:
        lo, hi = Fraction(sweep[0]), Fraction(sweep[1])
        heur = lambda_grid(hi, sweep_L, lo / hi)
    for lam, h in [(l, False) for l in grid] + [(l, True) for l in heur]:
        ev = f_lambda_evaluator(ob, lam)
        s, val = runner(ev, k)
        n_eval += ev.n_eval
        outputs.append((lam, s, val, h))
    pts = {(s, ob.mubar(s), ob.cbar(s)) for _, s, _, _ in outputs}
    frontier = non_dominated(list(pts))
    return {"lambda_star": lam_star, "lam_hat": lam_hat, "grid": grid, "heuristic_grid": heur,
            "outputs": outputs, "frontier": frontier, "n_eval": n_eval}
