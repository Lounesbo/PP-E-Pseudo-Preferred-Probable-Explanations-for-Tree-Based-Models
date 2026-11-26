"""
ppde_model.py -- Instance-level data structures for PPdE.

An explanation task is described by a `PPDEInstance`:
  * n           : number of Boolean (binarized) features, as in `forest.bina`;
  * x_lits      : the binarized instance, as signed literals (+v means "feature > threshold");
  * the trees, each given by its leaves as terms (pos_mask, neg_mask, label) over the n Booleans;
  * the vote weights alpha_i (1/m for a random forest) and the predicted class c;
  * the voting coalition F_c, the margin Delta_x and the candidate set I.

Conventions (identical to the k-PP code, `my_tree.py` / `my_forest.py`):
  * Boolean variable v (1..n) is the test (feature, threshold) of `forest.bina`, and the literal +v
    means x[feature] > threshold (right branch of scikit-learn), -v means x[feature] <= threshold;
  * errors are computed under the uniform distribution over {0,1}^n (as in `M_s`).

Explanations S are subsets of I, encoded as Python integers (bitmasks over the positions of I).
"""

from fractions import Fraction
import numpy as np


class Term:
    """A leaf of a tree seen as a conjunction of literals over the n Booleans."""
    __slots__ = ("pos", "neg", "size", "label", "a_mask", "b_mask")

    def __init__(self, pos, neg, label):
        self.pos = pos            # bitmask over Booleans (bit v-1): literals +v of the path
        self.neg = neg            # bitmask over Booleans: literals -v of the path
        self.size = bin(pos).count("1") + bin(neg).count("1")
        self.label = label
        self.a_mask = 0           # positions of I whose literal CONFLICTS with the term
        self.b_mask = 0           # positions of I whose literal is IN the term


class PPDEInstance:
    """
    Explanation task for one instance x of a weighted tree ensemble with binary votes.

    Parameters
    ----------
    n : int
        Number of Boolean features.
    x_lits : iterable of int
        Signed literals of the binarized instance (one per Boolean).
    trees : list of list of (iterable of int, int)
        For each tree, its leaves as (literals of the path, label in {0, 1}).
    alpha : list of Fraction or float, optional
        Vote weights (default: 1/m each, i.e. a random forest).
    I : iterable of int, optional
        Candidate set as signed literals (default: union of the decision paths of x in F_c).
    feature_of_var : dict, optional
        Maps a Boolean variable v to its original feature (for costs).
    """

    def __init__(self, n, x_lits, trees, alpha=None, I=None, feature_of_var=None):
        self.n = int(n)
        self.x_lits = [int(l) for l in x_lits]
        self.x_true = 0
        for l in self.x_lits:
            if l > 0:
                self.x_true |= 1 << (l - 1)
        m = len(trees)
        self.m = m
        self.alpha = [Fraction(1, m)] * m if alpha is None else [Fraction(a) for a in alpha]
        self.trees = []
        for leaves in trees:
            terms = []
            for lits, label in leaves:
                pos = neg = 0
                for l in lits:
                    l = int(l)
                    if l > 0:
                        pos |= 1 << (l - 1)
                    else:
                        neg |= 1 << (-l - 1)
                terms.append(Term(pos, neg, int(label)))
            self.trees.append(terms)

        # Predictions at x.
        self.votes = [self.tree_predict_mask(i, self.x_true) for i in range(m)]
        score1 = sum(a for a, v in zip(self.alpha, self.votes) if v == 1)
        self.c = 1 if score1 > Fraction(1, 2) else 0
        self.Fc = [i for i in range(m) if self.votes[i] == self.c]
        self.Delta = sum(self.alpha[i] for i in self.Fc) - Fraction(1, 2)

        # Candidate set I (signed literals) and bit positions.
        if I is None:
            I = set()
            for i in self.Fc:
                for t in self.trees[i]:
                    if self._satisfies(t, self.x_true):
                        I |= set(self._term_lits(t))
        self.I = sorted({int(l) for l in I}, key=abs)
        self.pos_of_lit = {l: j for j, l in enumerate(self.I)}
        self.full = (1 << len(self.I)) - 1

        # Masks of each term relative to I, and misclassifying terms of the coalition.
        for terms in self.trees:
            for t in terms:
                for j, l in enumerate(self.I):
                    v = abs(l) - 1
                    in_pos, in_neg = (t.pos >> v) & 1, (t.neg >> v) & 1
                    if (l > 0 and in_pos) or (l < 0 and in_neg):
                        t.b_mask |= 1 << j
                    elif (l > 0 and in_neg) or (l < 0 and in_pos):
                        t.a_mask |= 1 << j
        self.mis_terms = {i: [t for t in self.trees[i] if t.label != self.c] for i in self.Fc}
        # D = maximal term length, so that 2^(D - |t| + |B&S|) is an integer.
        self.D = max((t.size for terms in self.trees for t in terms), default=0)

        self.feature_of_var = feature_of_var or {}

    # ------------------------------------------------------------------ helpers
    @staticmethod
    def _satisfies(t, y_true):
        return (t.pos & ~y_true) == 0 and (t.neg & y_true) == 0

    @staticmethod
    def _term_lits(t):
        lits, v = [], 1
        pos, neg = t.pos, t.neg
        while pos or neg:
            if pos & 1:
                lits.append(v)
            if neg & 1:
                lits.append(-v)
            pos >>= 1
            neg >>= 1
            v += 1
        return lits

    def tree_predict_mask(self, i, y_true):
        for t in self.trees[i]:
            if self._satisfies(t, y_true):
                return t.label
        raise ValueError("no leaf of tree %d is satisfied" % i)

    def forest_predict_mask(self, y_true):
        s = sum(a for i, a in enumerate(self.alpha) if self.tree_predict_mask(i, y_true) == 1)
        return 1 if s > Fraction(1, 2) else 0

    # ----------------------------------------------------------- set utilities
    def mask_of(self, lits):
        s = 0
        for l in lits:
            s |= 1 << self.pos_of_lit[int(l)]
        return s

    def lits_of(self, s):
        return [self.I[j] for j in range(len(self.I)) if (s >> j) & 1]

    @staticmethod
    def size(s):
        return bin(s).count("1")

    # ----------------------------------------------------------------- costs
    def costs_from_features(self, feature_cost):
        """Cost w_i of each literal of I, inherited from its original feature.
        `feature_cost` maps an original feature (as in `feature_of_var`) to a positive number."""
        return [Fraction(feature_cost[self.feature_of_var[abs(l)]]) for l in self.I]


# ---------------------------------------------------------------------------
#  Adapter from scikit-learn + the k-PP structures (my_tree / my_forest)
# ---------------------------------------------------------------------------

def leaves_from_sklearn(estimator, bina):
    """Leaves of a scikit-learn tree as (literals, label), with the Booleans of `bina`
    (dict (feature+1, threshold) -> [var, count], as built by `my_forest.decision_forest`)."""
    ts = estimator.tree_
    leaves = []
    stack = [(0, [])]
    while stack:
        node, path = stack.pop()
        if ts.children_left[node] == -1:
            label = int(np.argmax(ts.value[node][0]))
            leaves.append((path, label))
            continue
        v = bina[(int(ts.feature[node]) + 1, ts.threshold[node])][0]
        stack.append((ts.children_left[node], path + [-v]))
        stack.append((ts.children_right[node], path + [v]))
    return leaves


def leaf_confidence(estimator, x):
    """Confidence P_i of a scikit-learn tree at x: majority proportion in the leaf reached by x."""
    leaf = estimator.apply(np.asarray(x, dtype=np.float32).reshape(1, -1))[0]
    val = np.asarray(estimator.tree_.value[leaf][0], dtype=float)
    return float(val.max() / val.sum())


def instance_from_forest(rf, forest, x, I=None):
    """Build a PPDEInstance from a fitted RandomForestClassifier `rf`, the k-PP
    `my_forest.decision_forest` built from it, and an instance `x` (original features).
    Classes must be {0, 1}."""
    bina = forest.bina
    n = len(bina)
    trees = [leaves_from_sklearn(est, bina) for est in rf.estimators_]
    x_lits = forest.binarized_instance(x)
    if I is None:
        I = forest.find_direct_reason(x)
    feature_of_var = {val[0]: key[0] for key, val in bina.items()}
    inst = PPDEInstance(n, x_lits, trees, alpha=None, I=I, feature_of_var=feature_of_var)
    inst.confidence = [leaf_confidence(est, x) for est in rf.estimators_]
    return inst
