"""
ppde_owa.py -- OWA selection, anchored lower bounds and Generalized Stratified Descent (GSD).
"""

from fractions import Fraction
from ppde_core import popcount
from ppde_greedy import f_lambda_evaluator, owa_evaluator, lazy_wgd, wgd


# ----------------------------------------------------------------------------- OWA
def owa_value(mu, c, theta, scale=1):
    """F_theta at (scale * mu, c); scale = kappa_k gives the normalization mubar_k (Section 'Scale')."""
    u1, u2 = Fraction(theta[0]), Fraction(theta[1])
    mu = Fraction(scale) * Fraction(mu)
    return u1 * max(mu, c) + u2 * min(mu, c)


def owa_select(frontier, theta, scale=1):
    """OWA-Select: argmin of F_theta over P~ (list of (S, mubar, cbar)), with mubar rescaled by `scale`.
    For theta = (1, 0), ties are broken lexicographically on (max, sum) (Section OWA-Select)."""
    if not frontier:
        return None
    u2, a = Fraction(theta[1]), Fraction(scale)
    def key(t):
        s, mu, c = t
        v = owa_value(mu, c, theta, a)
        return (v, a * mu + c, s) if u2 == 0 else (v, s)
    return min(frontier, key=key)


def lorenz_vector(mu, c):
    """L(S) = (max(mubar, cbar), mubar + cbar)  (Section OWA)."""
    return (max(mu, c), mu + c)


def lorenz_dominates(p, q):
    """True if the point p = (mu, c) Lorenz-dominates q: L(p) <= L(q) coordinate-wise, one strict."""
    Lp, Lq = lorenz_vector(*p), lorenz_vector(*q)
    return Lp[0] <= Lq[0] and Lp[1] <= Lq[1] and Lp != Lq


def lorenz_undominated(frontier, scale=1):
    """Elements of `frontier` (list of (S, mubar, cbar)) not Lorenz-dominated within it,
    for the criteria (scale * mubar, cbar)."""
    a = Fraction(scale)
    return [t for t in frontier
            if not any(lorenz_dominates((a * u[1], u[2]), (a * t[1], t[2])) for u in frontier)]


def is_lorenz_undominated(t, family, scale=1):
    a = Fraction(scale)
    return not any(lorenz_dominates((a * u[1], u[2]), (a * t[1], t[2])) for u in family)


def owa_ratio(mu, c):
    """mubar / cbar (Section 'scale'); None if cbar = 0."""
    return None if c == 0 else Fraction(mu) / Fraction(c)


# ------------------------------------------------------------------ anchored bounds
def anchored_lower_bound(ev, X, k):
    """Exact minimum over |S| <= k of the two modular lower bounds anchored at X
    (Proposition 'anchored'), for the objective of the evaluator `ev` (any supermodular G).
    Returns max(bound (a), bound (b)); uses O(|I|) evaluations."""
    ob = ev.ob
    p = ob.p
    full = ob.inst.full
    inX = [j for j in range(p) if (X >> j) & 1]
    outX = [j for j in range(p) if not (X >> j) & 1]
    gX = ev.value(X)
    g_empty = ev.value(0)
    g_full = ev.value(full)
    # (a): removals inside X, additions measured at the empty set
    a_rem = [v - gX for v in ev.values_removed(X, inX)] if inX else []
    a_add = [ev.value(1 << j) - g_empty for j in outX]
    # (b): removals measured at I, additions measured at X
    b_rem = [v - g_full for v in ev.values_removed(full, inX)] if inX else []
    b_add = [ev.value(X | (1 << j)) - gX for j in outX]

    def closed_form(rem, add):
        rem = sorted(rem)
        add = sorted(add)
        q = sum(1 for v in rem if v < 0)
        best = None
        for t in range(0, min(k, len(add)) + 1):
            need = max(len(inX) + t - k, q)
            if need > len(inX):
                continue
            val = gX + sum(add[:t], Fraction(0)) + sum(rem[:need], Fraction(0))
            best = val if best is None or val < best else best
        return best

    cands = [v for v in (closed_form(a_rem, a_add), closed_form(b_rem, b_add)) if v is not None]
    return max(cands)


def certified_ratio(ev, S, anchors, k):
    """G(S) / LB with LB = max(0, max over anchors X of the anchored bound).
    Returns (ratio or None if LB = 0, LB, G(S))."""
    lb = Fraction(0)
    for X in anchors:
        lb = max(lb, anchored_lower_bound(ev, X, k))
    g = ev.value(S)
    return (g / lb if lb > 0 else None), lb, g


# ---------------------------------------------------------------------------- GSD
def gsd_weights(ob, stratum_of_literal, J, base_weights=None, M=10, tau=1.0):
    """w_tau(x_i) = M^((1 - tau)(J - l)) * w_l for x_i in stratum I_l, l = 1..J.
    Strata are numbered from the LEAST (I_1) to the MOST (I_J) preferred (Section GSD).
    Returns the normalized weights wbar_tau (exact Fractions)."""
    base_weights = base_weights or {l: 1 for l in range(1, J + 1)}
    w = []
    for lit in ob.inst.I:
        l = stratum_of_literal[lit]
        w.append(Fraction(float(M) ** ((1 - float(tau)) * (J - l))) * Fraction(base_weights[l]))
    total = sum(w)
    return [x / total for x in w]


def gsd(ob, k, stratum_of_literal, J, base_weights=None, M=10, tau=1.0,
        rel_lambda=Fraction(1, 2), lazy=False, lam_if_zero=None):
    """Generalized Stratified Descent: WGD on f_{lambda,tau} with lambda = rel_lambda * lambda*_tau.
    When lambda*_tau = 0 this gives lambda = 0 and the costs (hence the strata) play no role;
    `lam_if_zero` (heuristic, no guarantee) is then used instead, if given.
    Returns a dict with S, lambda*_tau, lambda, whether the heuristic value was used, and the
    composition of S per stratum."""
    wbar = gsd_weights(ob, stratum_of_literal, J, base_weights, M, tau)
    lam_star_tau = ob.lambda_star(wbar)
    lam = Fraction(rel_lambda) * lam_star_tau
    heuristic = lam_star_tau == 0 and lam_if_zero is not None
    if heuristic:
        lam = Fraction(lam_if_zero)
    ev = f_lambda_evaluator(ob, lam, wbar)
    s, val = (lazy_wgd if lazy else wgd)(ev, k)
    comp = {l: 0 for l in range(1, J + 1)}
    for lit in ob.inst.lits_of(s):
        comp[stratum_of_literal[lit]] += 1
    return {"S": s, "lambda_star_tau": lam_star_tau, "lambda": lam, "heuristic": heuristic, "value": val,
            "composition": comp, "n_eval": ev.n_eval}
