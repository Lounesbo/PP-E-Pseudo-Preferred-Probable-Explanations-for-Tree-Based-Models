"""
ppde_certificates.py -- Certificates for the whole ensemble (Proposition 'certificates') and
Monte Carlo validation.

For S subset of I, with y uniform among the completions of x_S over {0,1}^n and
Z(y) = sum_{T_i in F_c} alpha_i 1[T_i(y) != c]:
  * first moment  m(S) = E[Z] = sum_i alpha_i eps_i(S);
  * second moment v(S) = Var[Z] = sum_{i,j} alpha_i alpha_j pi_ij(S) - m(S)^2,
    pi_ij(S) = Pr[T_i(y) != c and T_j(y) != c], computed by pairing compatible leaves;
  * Markov:   eps_{F,x}(S) <= m(S) / Delta_x;
  * Cantelli: eps_{F,x}(S) <= v / (v + (Delta_x - m)^2)  when m(S) < Delta_x.
Everything is exact (Fractions); the Monte Carlo estimate is only used to check the certificates.
"""

from fractions import Fraction
import numpy as np
from ppde_core import popcount, _to_int_weights


class Certifier:
    """Precomputes, for one explanation task, the leaf pairs needed by the second moment.
    Memory and time are quadratic in the number of misclassifying leaves of F_c."""

    def __init__(self, inst, second_moment=True):
        self.inst = inst
        Fc = inst.Fc
        self.p = len(inst.I)
        alpha_int = _to_int_weights([inst.alpha[i] for i in Fc], max_den=10**12)
        # alpha_int = alpha_den * alpha (exact for rational vote weights such as 1/m)
        self.alpha_den = Fraction(sum(alpha_int)) / sum(inst.alpha[i] for i in Fc) if Fc else Fraction(1)
        terms, tree_of = [], []
        for k, i in enumerate(Fc):
            for t in inst.mis_terms[i]:
                terms.append(t)
                tree_of.append(k)
        self.terms = terms
        T = len(terms)
        self.T = T
        self.D = inst.D
        self.A = np.array([[(t.a_mask >> j) & 1 for j in range(self.p)] for t in terms],
                          dtype=np.int64).reshape(T, self.p)
        self.B = np.array([[(t.b_mask >> j) & 1 for j in range(self.p)] for t in terms],
                          dtype=np.int64).reshape(T, self.p)
        self.size = np.array([t.size for t in terms], dtype=np.int64)
        self.tree_of = np.array(tree_of, dtype=np.int64)
        self.w = np.array([alpha_int[k] for k in tree_of], dtype=np.int64)
        self.second_moment = second_moment and T > 0
        if self.second_moment:
            self._pairs()

    def _pairs(self):
        """Compatibility and union size of every pair of misclassifying leaves (over all n Booleans)."""
        n = self.inst.n
        used = sorted({v for t in self.terms for v in range(n) if ((t.pos | t.neg) >> v) & 1})
        idx = {v: j for j, v in enumerate(used)}
        P = np.zeros((self.T, len(used)), dtype=np.float32)
        Nn = np.zeros((self.T, len(used)), dtype=np.float32)
        for r, t in enumerate(self.terms):
            for v in used:
                if (t.pos >> v) & 1:
                    P[r, idx[v]] = 1
                if (t.neg >> v) & 1:
                    Nn[r, idx[v]] = 1
        clash = (P @ Nn.T) + (Nn @ P.T)                      # literals in opposite signs
        common = (P @ P.T) + (Nn @ Nn.T)                     # shared literals
        self.compat = clash < 0.5
        self.union = (self.size[:, None] + self.size[None, :] - np.rint(common)).astype(np.int64)

    # ----------------------------------------------------------------- moments
    def _per_term(self, s):
        v = np.array([(s >> j) & 1 for j in range(self.p)], dtype=np.int64)
        return v, self.A @ v, self.B @ v

    def first_moment(self, s):
        """m(S) = sum_i alpha_i eps_i(S) (exact Fraction)."""
        if self.T == 0:
            return Fraction(0)
        _, a, b = self._per_term(s)
        vals = np.where(a == 0, np.left_shift(np.int64(1), self.D - self.size + b), 0)
        num = int(np.sum(vals * self.w))
        return Fraction(num, 1 << self.D) / self.alpha_den

    def second_moment_raw(self, s):
        """E[Z^2] = sum_{i,j} alpha_i alpha_j pi_ij(S) (exact Fraction)."""
        if self.T == 0:
            return Fraction(0)
        if not self.second_moment:
            raise RuntimeError("second moment disabled")
        v, a, b = self._per_term(s)
        cols = np.nonzero(v)[0]
        if len(cols):
            Bs = self.B[:, cols]
            inter = Bs @ Bs.T
        else:
            inter = np.zeros((self.T, self.T), dtype=np.int64)
        kb = b[:, None] + b[None, :] - inter               # |(b_t U b_u) & S|
        ok = self.compat & (a[:, None] == 0) & (a[None, :] == 0)
        e = 2 * self.D - self.union + kb                   # >= 0
        vals = np.where(ok, np.left_shift(np.int64(1), np.where(ok, e, 0)), 0)
        num = int(self.w @ (vals @ self.w))
        return Fraction(num, 1 << (2 * self.D)) / (self.alpha_den ** 2)

    def certificates(self, s):
        """Dict with m, v, the Markov and Cantelli bounds (capped at 1), the best bound,
        the certified level delta_0 = 1 - min(1, best), and whether it is informative (best < 1)."""
        Delta = self.inst.Delta
        m = self.first_moment(s)
        markov = min(Fraction(1), m / Delta) if Delta > 0 else Fraction(1)
        out = {"m": m, "markov": markov}
        best = markov
        if self.second_moment:
            v = self.second_moment_raw(s) - m * m
            out["v"] = v
            if m < Delta:
                cant = v / (v + (Delta - m) ** 2) if v + (Delta - m) ** 2 > 0 else Fraction(0)
            else:
                cant = Fraction(1)
            out["cantelli"] = min(Fraction(1), cant)
            best = min(best, out["cantelli"])
        out["best"] = best
        out["delta0"] = 1 - best
        out["informative"] = best < 1
        return out


# --------------------------------------------------------------- Monte Carlo
class ForestSampler:
    """Evaluates the ensemble on Boolean vectors y in {0,1}^n (vectorized over samples)."""

    def __init__(self, inst):
        self.inst = inst
        self.models = []
        for terms in inst.trees:
            used = sorted({v for t in terms for v in range(inst.n) if ((t.pos | t.neg) >> v) & 1})
            idx = {v: j for j, v in enumerate(used)}
            P = np.zeros((len(used), len(terms)), dtype=np.float32)
            Nn = np.zeros((len(used), len(terms)), dtype=np.float32)
            npos = np.zeros(len(terms), dtype=np.float32)
            for r, t in enumerate(terms):
                for v in used:
                    if (t.pos >> v) & 1:
                        P[idx[v], r] = 1
                        npos[r] += 1
                    if (t.neg >> v) & 1:
                        Nn[idx[v], r] = 1
            labels = np.array([t.label for t in terms], dtype=np.int64)
            self.models.append((np.array(used, dtype=np.int64), P, Nn, npos, labels))
        self.alpha = np.array([float(a) for a in inst.alpha])

    def predict_trees(self, Y):
        """Y: (N, n) array of 0/1.  Returns (N, m) array of tree votes."""
        out = np.zeros((Y.shape[0], len(self.models)), dtype=np.int64)
        for i, (used, P, Nn, npos, labels) in enumerate(self.models):
            if len(used) == 0:
                out[:, i] = labels[0]
                continue
            Yu = Y[:, used].astype(np.float32)
            score = Yu @ P + (1 - Yu) @ Nn                    # satisfied literals per leaf
            need = npos + Nn.sum(axis=0)
            hit = np.isclose(score, need[None, :])
            out[:, i] = labels[np.argmax(hit, axis=1)]
        return out

    def predict_forest(self, Y, exact_alpha=True):
        votes = self.predict_trees(Y)
        m = len(self.models)
        if len(set(self.inst.alpha)) == 1:                    # random forest: majority of votes
            return (2 * votes.sum(axis=1) > m).astype(np.int64)
        if exact_alpha:
            score = [sum((self.inst.alpha[i] for i in range(len(self.models)) if row[i] == 1), Fraction(0))
                     for row in votes]
            return np.array([1 if sc > Fraction(1, 2) else 0 for sc in score])
        return (votes @ self.alpha > 0.5).astype(np.int64)


def monte_carlo_error(inst, s, N=10_000, seed=0, sampler=None, conf=0.95):
    """Estimate eps_{F,x}(S) from N completions of x_S drawn uniformly over {0,1}^n,
    with a Clopper-Pearson interval.  Returns (estimate, low, high, errors, N)."""
    from scipy.stats import beta
    sampler = sampler or ForestSampler(inst)
    rng = np.random.default_rng(seed)
    Y = rng.integers(0, 2, size=(N, inst.n), dtype=np.int8)
    for l in inst.lits_of(s):
        Y[:, abs(l) - 1] = 1 if l > 0 else 0
    pred = sampler.predict_forest(Y)
    k = int(np.sum(pred != inst.c))
    a = (1 - conf) / 2
    low = 0.0 if k == 0 else float(beta.ppf(a, k, N - k + 1))
    high = 1.0 if k == N else float(beta.ppf(1 - a, k + 1, N - k))
    return k / N, low, high, k, N
