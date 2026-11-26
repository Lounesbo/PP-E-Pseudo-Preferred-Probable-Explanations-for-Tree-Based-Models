"""
test_ppde.py -- Checks of the PPdE code.  Run:  python test_ppde.py   (about one minute)

1. Running example of the paper: exact values of mubar, cbar, lambda*, gamma, Markov, Cantelli.
2. Random small forests: exact pseudo-error and certificates against brute force over {0,1}^n,
   plain WGD = lazy WGD (value), anchored bounds <= true minimum over |S| <= k,
   OWA-Select returns a Lorenz-undominated element (Corollary owa-pareto-lorenz).
"""

import random
from fractions import Fraction as Fr
from itertools import combinations, product

from ppde_model import PPDEInstance
from ppde_core import Objective, popcount
from ppde_greedy import wgd, lazy_wgd, f_lambda_evaluator, owa_evaluator, pfe
from ppde_owa import anchored_lower_bound, owa_select, owa_value, is_lorenz_undominated, lorenz_dominates
from ppde_certificates import Certifier, monte_carlo_error


# ------------------------------------------------------------- running example
def conj(a, b):
    return [([-a], 0), ([a, -b], 0), ([a, b], 1)]


def running_example():
    trees = [conj(1, 2), [([-4], 0), ([4], 1)], conj(1, 4), conj(3, 4), conj(2, 3)]
    return PPDEInstance(4, [1, 2, 3, 4], trees)


def test_running_example():
    inst = running_example()
    assert inst.c == 1 and inst.Delta == Fr(1, 2)
    ob = Objective(inst, costs=[1, 2, 1, 4])
    M = inst.mask_of
    expected = {(1, 2): (Fr(9, 56), Fr(3, 8)), (1, 3): (Fr(5, 28), Fr(1, 4)),
                (3, 4): (Fr(1, 8), Fr(5, 8)), (1, 4): (Fr(1, 8), Fr(5, 8)),
                (2, 4): (Fr(1, 7), Fr(3, 4)), (1, 3, 4): (Fr(1, 28), Fr(3, 4)),
                (1, 2, 3, 4): (Fr(0), Fr(1))}
    for S, (mu, c) in expected.items():
        assert ob.mubar(M(list(S))) == mu and ob.cbar(M(list(S))) == c, S
    lam = ob.lambda_star()
    assert lam == Fr(3, 28)
    assert ob.curvature(lam / 2) == Fr(24, 25)
    C = Certifier(inst)
    cert = {(1, 2): (Fr(9, 10), Fr(35, 36)), (3, 4): (Fr(7, 10), Fr(19, 28)),
            (1, 4): (Fr(7, 10), Fr(19, 28)), (1, 3, 4): (Fr(2, 5), Fr(4, 13))}
    for S, (mk, ca) in cert.items():
        cs = C.certificates(M(list(S)))
        assert cs["markov"] == mk and cs["cantelli"] == ca, S
    print("running example: OK")


# ---------------------------------------------------------- random brute force
def random_tree(rng, n, depth):
    """Random decision tree as a list of (literals, label), splitting on random variables."""
    leaves = []

    def grow(path, d):
        free = [v for v in range(1, n + 1) if v not in {abs(l) for l in path}]
        if d == 0 or not free or rng.random() < 0.2:
            leaves.append((list(path), rng.randint(0, 1)))
            return
        v = rng.choice(free)
        grow(path + [-v], d - 1)
        grow(path + [v], d - 1)

    grow([], depth)
    return leaves


def tree_eval(tree, y):
    for lits, lab in tree:
        if all((y[abs(l) - 1] == 1) == (l > 0) for l in lits):
            return lab
    raise AssertionError("no leaf")


def brute(inst, trees, s):
    """Exact mu_{F_c,x}(S) (margin weights) and eps_{F,x}(S) by enumeration of {0,1}^n."""
    fixed = {abs(l) - 1: int(l > 0) for l in inst.lits_of(s)}
    free = [v for v in range(inst.n) if v not in fixed]
    mu, err, tot = Fr(0), 0, 0
    for bits in product((0, 1), repeat=len(free)):
        y = [0] * inst.n
        for v, b in fixed.items():
            y[v] = b
        for v, b in zip(free, bits):
            y[v] = b
        votes = [tree_eval(t, y) for t in trees]
        mu += sum((inst.alpha[i] for i in inst.Fc if votes[i] != inst.c), Fr(0))
        err += int((2 * sum(votes) > len(trees)) != bool(inst.c))
        tot += 1
    return mu, Fr(err, tot)


def test_random(n_cases=40, seed=1):
    rng = random.Random(seed)
    done = 0
    while done < n_cases:
        n = rng.randint(4, 8)
        m = rng.choice([3, 5, 7])
        trees = [random_tree(rng, n, rng.randint(1, 4)) for _ in range(m)]
        x = [rng.choice([v, -v]) for v in range(1, n + 1)]
        inst = PPDEInstance(n, x, trees)
        if inst.Delta <= 0:
            continue
        costs = [rng.randint(1, 5) for _ in inst.I]
        ob = Objective(inst, costs=costs)
        if ob.N0 == 0:
            continue
        C = Certifier(inst)
        p = len(inst.I)
        mu0, _ = brute(inst, trees, 0)
        for r in range(p + 1):
            for S in combinations(range(p), r):
                s = sum(1 << j for j in S)
                mu, eps = brute(inst, trees, s)
                assert ob.mubar(s) == mu / mu0, "mubar"
                pos = [j for j in range(p) if (s >> j) & 1]
                assert ob.N_remove_all(s, pos) == ob._N_remove_all_direct(s, pos), "N_remove_all"
                cs = C.certificates(s)
                assert cs["m"] == mu / 2 ** (n - r), "first moment"
                assert eps <= cs["best"], "certificate violated"
        k = rng.randint(1, max(1, p - 1))
        lam = ob.lambda_star() / 2
        for ev_fn in (lambda: f_lambda_evaluator(ob, lam), lambda: owa_evaluator(ob, (Fr(3, 4), Fr(1, 4)))):
            s1, v1 = wgd(ev_fn(), k)
            if ev_fn().combine(0, 0) == 0 and lam >= 0:   # f_lambda: supermodular, lazy = plain
                s2, v2 = lazy_wgd(ev_fn(), k)
                assert v1 == v2, "lazy WGD"
        # integer fast path of WGD = generic Fraction path
        ev_fast = f_lambda_evaluator(ob, lam)
        ev_slow = f_lambda_evaluator(ob, lam); del ev_slow.lam
        assert wgd(ev_fast, k) == wgd(ev_slow, k), "WGD fast path"
        # anchored bounds never exceed the true minimum of f_lambda over |S| <= k
        ev = f_lambda_evaluator(ob, lam)
        opt = min(ev.value(sum(1 << j for j in S)) for r in range(k + 1) for S in combinations(range(p), r))
        for X in (0, inst.full, s1):
            assert anchored_lower_bound(ev, X, k) <= opt, "anchored bound"
        P = pfe(ob, k, sweep_always=True)
        assert P["frontier"]
        # Corollary owa-pareto-lorenz on a random family C (all sets of size <= k)
        fam = [(sum(1 << j for j in S), ob.mubar(sum(1 << j for j in S)), ob.cbar(sum(1 << j for j in S)))
               for r in range(k + 1) for S in combinations(range(p), r)]
        kap = ob.mubar_k_scale(k)
        for s_ in range(1 << p):                               # mubar_k = kappa_k * mubar
            assert ob.mubar_k(s_, k) == kap * ob.mubar(s_), "mubar_k scale"
        for C in (P["frontier"], fam):
            for th in ((Fr(3, 4), Fr(1, 4)), (Fr(2, 3), Fr(1, 3)), (Fr(1), Fr(0))):
                for a in (1, kap):
                    assert is_lorenz_undominated(owa_select(C, th, a), C, a), "Lorenz"
        # OWA with mubar_k: evaluator = owa_value, supermodular, anchored bound <= optimum
        evk = owa_evaluator(ob, (Fr(1, 2), Fr(1, 2)), scale=kap)
        U = list(range(1 << p))
        G = {s_: evk.value(s_) for s_ in U}
        assert all(G[s_] == owa_value(ob.mubar(s_), ob.cbar(s_), (Fr(1, 2), Fr(1, 2)), kap) for s_ in U), "owa scale"
        assert all(G[a_ | b_] + G[a_ & b_] >= G[a_] + G[b_] for a_ in U for b_ in U), "supermodular"
        optk = min(G[s_] for s_ in U if popcount(s_) <= k)
        for X in (0, inst.full):
            assert anchored_lower_bound(evk, X, k) <= optk, "anchored bound (mubar_k)"
        done += 1
    print("random brute-force checks (%d forests): OK" % n_cases)


def test_lorenz():
    assert lorenz_dominates((Fr(1, 4), Fr(1, 4)), (Fr(1, 2), Fr(0)))      # (1/4,1/2) <= (1/2,1/2)
    assert not lorenz_dominates((Fr(1, 2), Fr(0)), (Fr(1, 4), Fr(1, 4)))
    assert not lorenz_dominates((Fr(1, 4), Fr(1, 4)), (Fr(1, 4), Fr(1, 4)))
    print("Lorenz: OK")


def test_monte_carlo():
    inst = running_example()
    est, lo, hi, _, _ = monte_carlo_error(inst, inst.mask_of([3, 4]), N=20000, seed=0)
    assert lo <= 0.25 <= hi
    print("Monte Carlo: OK")


if __name__ == "__main__":
    test_running_example()
    test_monte_carlo()
    test_lorenz()
    test_random()
