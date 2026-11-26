"""
ppde_core.py -- Exact pseudo-error, normalized criteria, lambda*, curvature and rho.

All quantities entering the optimization are computed EXACTLY (Python integers / Fractions):
lambda* can be tiny (Remark "Magnitude of lambda*"), and in floating point the cost term
lambda * cbar(S) would vanish next to mubar(S).

For a tree T_i of F_c and S subset of I (bitmask), under the uniform distribution over {0,1}^n:
    eps_i(S) = sum over misclassifying leaves t consistent with x_S of 2^(|t & x_S| - |t|),
which is the quantity of `M_s` (k-PP code) divided by 2^(n-|S|).  We store
    E_i(S) = 2^D * eps_i(S)   (an integer, D = maximal leaf depth).
The pseudo-error is  mu_{F_c,x}(S) = 2^(n-|S|) * sum_i omega_i eps_i(S), hence
    mubar(S) = N(S) / (N(empty) * 2^|S|),   N(S) = sum_i omega'_i E_i(S),
with integer pseudo-weights omega'_i proportional to omega_i.
"""

from fractions import Fraction
from math import lcm, exp, log10, log
import numpy as np


def popcount(s):
    return bin(s).count("1")


def _to_int_weights(weights, max_den=10**6):
    """Integer weights proportional to `weights`.  Exact when the common denominator is at
    most `max_den` (e.g. margin weights 1/m); otherwise rounded to 1/max_den (confidence weights),
    which keeps all products within int64."""
    fr = [Fraction(w) for w in weights]
    den = 1
    for f in fr:
        den = lcm(den, f.denominator)
        if den > max_den:
            break
    if den <= max_den:
        return [int(f * den) for f in fr]
    return [round(f * max_den) for f in fr]


class Objective:
    """
    Pseudo-error and cost of an explanation task.

    Parameters
    ----------
    inst : ppde_model.PPDEInstance
    costs : list of numbers, one per literal of inst.I (default: unit costs)
    pseudo_weights : "margin" (omega_i = alpha_i, default), "confidence" (omega_i = 1 - P_i,
        needs inst.confidence), or an explicit list of weights indexed like inst.Fc.
    """

    def __init__(self, inst, costs=None, pseudo_weights="margin"):
        self.inst = inst
        self.p = len(inst.I)
        Fc = inst.Fc
        if isinstance(pseudo_weights, str):
            if pseudo_weights == "margin":
                omega = [inst.alpha[i] for i in Fc]
            elif pseudo_weights == "confidence":
                omega = [Fraction(1) - Fraction(inst.confidence[i]).limit_denominator(10**6) for i in Fc]
            else:
                raise ValueError(pseudo_weights)
        else:
            omega = list(pseudo_weights)
        self.omega = [Fraction(w) for w in omega]
        self.omega_int = _to_int_weights(self.omega) if any(self.omega) else [0] * len(Fc)

        # Term arrays of the misclassifying leaves of the coalition.
        rows_a, rows_b, sizes, tree_of = [], [], [], []
        for k, i in enumerate(Fc):
            for t in inst.mis_terms[i]:
                rows_a.append([(t.a_mask >> j) & 1 for j in range(self.p)])
                rows_b.append([(t.b_mask >> j) & 1 for j in range(self.p)])
                sizes.append(t.size)
                tree_of.append(k)
        nt = len(sizes)
        self.A = np.array(rows_a, dtype=np.int64).reshape(nt, self.p)
        self.B = np.array(rows_b, dtype=np.int64).reshape(nt, self.p)
        self.D = inst.D
        self.base_exp = self.D - np.array(sizes, dtype=np.int64)       # D - |t| >= 0
        self.tree_of = np.array(tree_of, dtype=np.int64)
        self.term_w = np.array([self.omega_int[k] for k in tree_of], dtype=np.int64)
        self.nF = len(Fc)

        # Costs.
        if costs is None:
            costs = [1] * self.p
        self.w = [Fraction(c) for c in costs]
        if any(c <= 0 for c in self.w):
            raise ValueError("costs must be positive")
        total = sum(self.w)
        self.wbar = [c / total for c in self.w]

        self.N0 = self.N(0)
        self._cache = {}

    # ------------------------------------------------------------ evaluation
    def _vec(self, s):
        return np.array([(s >> j) & 1 for j in range(self.p)], dtype=np.int64)

    def _term_values(self, conf, kb):
        """2^(D-|t|+|B&S|) for consistent terms, 0 otherwise (exact int64)."""
        e = self.base_exp + kb
        return np.where(conf == 0, np.left_shift(np.int64(1), e), 0)

    def E_trees(self, s):
        """Vector (E_i(S))_{i in F_c} of exact integers."""
        v = self._vec(s)
        vals = self._term_values(self.A @ v, self.B @ v)
        out = np.zeros(self.nF, dtype=np.int64)
        np.add.at(out, self.tree_of, vals)
        return [int(z) for z in out]

    def N(self, s):
        v = self._vec(s)
        vals = self._term_values(self.A @ v, self.B @ v)
        return int(np.sum(vals * self.term_w))

    def N_remove_all(self, s, positions):
        """N(S minus {j}) for every j in `positions` (vectorized, exact).

        Removing j from S only changes the terms that contain j:
          * a consistent term (a_t = 0) with j in b_t loses one fixed literal, its value halves;
          * a term whose ONLY conflict is j (a_t = 1, A_tj = 1) becomes consistent.
        Hence N(S minus j) = N(S) - sum_t [a_t=0] w_t v_t/2 B_tj + sum_t [a_t=1] w_t 2^(e_t) A_tj."""
        v = self._vec(s)
        a, b = self.A @ v, self.B @ v
        e = self.base_exp + b
        cols = np.array(positions, dtype=np.int64)
        pw = np.left_shift(np.int64(1), e) * self.term_w          # w_t 2^(e_t)
        cons = np.where(a == 0, pw, 0)
        NS = int(cons.sum())
        lose = (cons // 2) @ self.B[:, cols]                     # e_t >= 1 whenever B_tj = 1 and j in S
        gain = np.where(a == 1, pw, 0) @ self.A[:, cols]
        return [NS - int(l) + int(g) for l, g in zip(lose, gain)]

    def _N_remove_all_direct(self, s, positions):
        """Reference implementation of N_remove_all (used by the tests)."""
        v = self._vec(s)
        a, b = self.A @ v, self.B @ v
        cols = np.array(positions, dtype=np.int64)
        conf = a[:, None] - self.A[:, cols]
        kb = b[:, None] - self.B[:, cols]
        e = self.base_exp[:, None] + kb
        vals = np.where(conf == 0, np.left_shift(np.int64(1), e), 0)
        return [int(z) for z in (vals * self.term_w[:, None]).sum(axis=0)]

    # ------------------------------------------------------ normalized criteria
    def mubar(self, s):
        r = self._cache.get(s)
        if r is None:
            r = Fraction(self.N(s), self.N0 << popcount(s))
            self._cache[s] = r
        return r

    def mubar_from_N(self, Ns, size):
        return Fraction(Ns, self.N0 << size)

    def cbar(self, s):
        return sum((self.wbar[j] for j in range(self.p) if (s >> j) & 1), Fraction(0))

    def f(self, s, lam):
        return self.mubar(s) + Fraction(lam) * self.cbar(s)

    def mubar_k_scale(self, k):
        """Constant kappa_k = mubar_k(S) / mubar(S) = 2^k * eps0_bar (Section 'Scale'), exact.
        OWA with the layer normalization mubar_k is OWA on (kappa_k * mubar, cbar)."""
        return Fraction(self.N0 << k, sum(self.omega_int) << self.D)

    def mubar_k(self, s, k):
        """Layer normalization of Section 'Scale': mu_{F_c,x}(S) / (2^(n-k) * sum omega)."""
        return Fraction(self.N(s) << (k - popcount(s)), sum(self.omega_int) << self.D) if k >= popcount(s) \
            else Fraction(self.N(s), (sum(self.omega_int) << self.D) << (popcount(s) - k))

    # ---------------------------------------------------------- regime, curvature
    def lambda_star(self, wbar=None):
        """lambda* = min_i (mubar(I minus i) - mubar(I)) / wbar_i  (Lemma f-lambda), exact.
        `wbar` overrides the normalized costs (used by GSD for lambda*_tau)."""
        wbar = self.wbar if wbar is None else wbar
        full = self.inst.full
        if self.p == 0:
            return Fraction(0)
        mI = self.mubar(full)
        Ns = self.N_remove_all(full, list(range(self.p)))
        return min((self.mubar_from_N(Ns[j], self.p - 1) - mI) / wbar[j] for j in range(self.p))

    def curvature(self, lam):
        """gamma_lambda (Lemma curvature): 1 - min_i N_i / D_i over the i with D_i > 0."""
        lam = Fraction(lam)
        full = self.inst.full
        f_full = self.f(full, lam)
        f_empty = self.f(0, lam)
        Ns = self.N_remove_all(full, list(range(self.p)))
        ratios = []
        for j in range(self.p):
            Ni = self.mubar_from_N(Ns[j], self.p - 1) + lam * (1 - self.wbar[j]) - f_full
            Di = f_empty - self.f(1 << j, lam)
            if Di > 0:
                ratios.append(Ni / Di)
        return Fraction(1) - min(ratios) if ratios else Fraction(1)


def rho_from_gamma(gamma):
    """(e^p - 1)/p with p = gamma/(1-gamma) (Fact Il'ev).  Returns (rho, log10 rho);
    rho is float('inf') when it overflows."""
    gamma = Fraction(gamma)
    if gamma >= 1:
        return float("inf"), float("inf")
    if gamma == 0:
        return 1.0, 0.0
    p = float(gamma / (1 - gamma))
    if p > 700:
        return float("inf"), (p - log(p)) / log(10)
    r = (exp(p) - 1) / p
    return r, log10(r)
