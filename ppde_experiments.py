"""
ppde_experiments.py -- High-level functions to run the experiments of the paper from a notebook.

Typical use (random forests only, classes {0, 1}):

    from ppde_experiments import train_forest, random_feature_costs, run_dataset
    rf, forest = train_forest(X_train, y_train, n_trees=50, max_depth=6, seed=0)
    costs = random_feature_costs(X_train.shape[1], seed=0)
    df = run_dataset(rf, forest, X_test[:100], costs, k=5)

Each row of the returned DataFrame is one explained instance; the columns are the measures of
the experimental protocol (Section 7.1).  Exact quantities are converted to floats in the
DataFrame (lambda* is also given as log10 to keep tiny values readable).
"""

import time
from fractions import Fraction
from math import log10
import numpy as np
import pandas as pd

import my_tree as mt
import my_forest as mf
from ppde_model import instance_from_forest
from ppde_core import Objective, rho_from_gamma, popcount
from ppde_greedy import pfe, wgd, lazy_wgd, f_lambda_evaluator, owa_evaluator
from ppde_owa import owa_select, owa_value, certified_ratio, gsd, lorenz_undominated, is_lorenz_undominated
from ppde_certificates import Certifier, ForestSampler, monte_carlo_error

DEFAULT_THETAS = ((Fraction(1, 2), Fraction(1, 2)), (Fraction(3, 4), Fraction(1, 4)), (Fraction(1), Fraction(0)))


# ------------------------------------------------------------------- set-up
def train_forest(X, y, n_trees=50, max_depth=6, seed=0, **rf_kwargs):
    """Train a scikit-learn random forest and build the k-PP `decision_forest` from it
    (numerical features are binarized on the fly by the thresholds of the trees)."""
    from sklearn.ensemble import RandomForestClassifier
    rf = RandomForestClassifier(n_estimators=n_trees, max_depth=max_depth, random_state=seed, **rf_kwargs)
    rf.fit(np.asarray(X), np.asarray(y))
    if set(np.unique(y)) - {0, 1}:
        raise ValueError("classes must be 0 and 1")
    trees = []
    for est in rf.estimators_:
        t = mt.decision_tree()
        t.from_DecisionTreeClassifier(est)
        trees.append(t)
    forest = mf.decision_forest(trees)
    forest.labels = rf.classes_
    return rf, forest


def random_feature_costs(n_features, low=1, high=5, seed=0):
    """Cost of each ORIGINAL feature (1-based index, as in forest.bina), drawn uniformly in
    {low, ..., high}; binarized features inherit the cost of their original feature."""
    rng = np.random.default_rng(seed)
    return {j + 1: int(rng.integers(low, high + 1)) for j in range(n_features)}


def _f(x):
    return None if x is None else float(x)


def _log10(x):
    x = Fraction(x)
    if x <= 0:
        return None
    return log10(x.numerator) - log10(x.denominator)


# ------------------------------------------------------------ explanation report
def _report(prefix, ob, cert, sampler, S, G_ev, frontier, k, mc_N, seed):
    inst = ob.inst
    out = {}
    mu, c = ob.mubar(S), ob.cbar(S)
    out[prefix + "size"] = popcount(S)
    out[prefix + "mubar"] = float(mu)
    out[prefix + "cbar"] = float(c)
    out[prefix + "ratio_mu_c"] = _f(mu / c) if c > 0 else None
    out[prefix + "ratio_muk_c"] = _f(ob.mubar_k(S, k) / c) if c > 0 else None
    cs = cert.certificates(S)
    out[prefix + "markov"] = float(cs["markov"])
    if "cantelli" in cs:
        out[prefix + "cantelli"] = float(cs["cantelli"])
    out[prefix + "delta0"] = float(cs["delta0"])
    out[prefix + "informative"] = bool(cs["informative"])
    if G_ev is not None:
        r1, lb1, g = certified_ratio(G_ev, S, [0, inst.full], k)
        anchors = [0, inst.full, S] + [t[0] for t in frontier]
        r2, lb2, _ = certified_ratio(G_ev, S, anchors, k)
        out[prefix + "G"] = float(g)
        out[prefix + "log10_ratio_cert_ext"] = None if r1 is None else _log10(r1)
        out[prefix + "log10_ratio_cert_all"] = None if r2 is None else _log10(r2)
    if mc_N:
        est, lo, hi, _, _ = monte_carlo_error(inst, S, N=mc_N, seed=seed, sampler=sampler)
        out[prefix + "mc_err"] = est
        out[prefix + "mc_low"] = lo
        out[prefix + "mc_high"] = hi
        out[prefix + "cert_holds"] = bool(lo <= float(cs["best"]) + 1e-12)
    return out


def run_instance(rf, forest, x, feature_cost, k=5, beta=Fraction(1, 2), L=20,
                 sweep=(Fraction(1, 1000), Fraction(100)), sweep_L=20,
                 thetas=DEFAULT_THETAS, mc_N=10_000, second_moment=True, ablations=True,
                 strata=None, J=3, gsd_taus=(0, 0.25, 0.5, 0.75, 1), gsd_M=10, gsd_lam_if_zero=None,
                 owa_norm="k", seed=0):
    """Run the whole PPdE pipeline on one instance and return a flat dict of measures.

    feature_cost : dict original feature (1-based) -> positive cost.
    strata       : dict original feature (1-based) -> stratum in 1..J (I_1 least preferred);
                   if given, GSD is run for each tau in gsd_taus.
    gsd_lam_if_zero : lambda used by GSD when lambda*_tau = 0 (heuristic; None = keep lambda = 0).
    owa_norm     : "k" = OWA on (mubar_k, cbar), the normalization of Section 'Scale' (default);
                   "1" = OWA on (mubar, cbar).
    Returns None when the instance is not explainable (tied vote, or F_c never errs)."""
    t0 = time.perf_counter()
    inst = instance_from_forest(rf, forest, x)
    res = {"n_bool": inst.n, "m": inst.m, "Fc_size": len(inst.Fc), "I_size": len(inst.I),
           "Delta": float(inst.Delta), "c": inst.c}
    if inst.Delta <= 0:
        res["skipped"] = "tie"
        return res
    ob = Objective(inst, costs=inst.costs_from_features(feature_cost))
    if ob.N0 == 0:
        res["skipped"] = "no_error"
        return res
    res["skipped"] = None
    res["owa_norm"] = owa_norm
    owa_scale = ob.mubar_k_scale(k) if owa_norm == "k" else Fraction(1)
    res["owa_scale"] = float(owa_scale)
    res["time_setup"] = time.perf_counter() - t0

    # lambda*, PFE (plain vectorized WGD; heuristic sweep when lambda* = 0)
    t = time.perf_counter()
    P = pfe(ob, k, beta=beta, L=L, sweep=sweep, sweep_L=sweep_L)
    res["time_pfe"] = time.perf_counter() - t
    lam_star, lam_hat, frontier = P["lambda_star"], P["lam_hat"], P["frontier"]
    res["lambda_star"] = float(lam_star)
    res["log10_lambda_star"] = _log10(lam_star)
    res["lambda_star_zero"] = lam_star == 0
    res["pfe_size"] = len(frontier)
    res["pfe_cbar_min"] = float(min(t[2] for t in frontier))
    res["pfe_cbar_max"] = float(max(t[2] for t in frontier))
    res["pfe_heuristic"] = bool(P["heuristic_grid"])
    res["n_eval_pfe"] = P["n_eval"]

    # lambda = 0 versus lambda in (0, lam_hat] (only defined when lambda* > 0)
    S0, _ = wgd(f_lambda_evaluator(ob, 0), k)
    guaranteed = [s for lam, s, _, h in P["outputs"] if not h and lam > 0]
    res["differs_from_lambda0"] = any(s != S0 for s in guaranteed) if guaranteed else None
    heur = [s for lam, s, _, h in P["outputs"] if h]
    res["differs_from_lambda0_heuristic"] = any(s != S0 for s in heur) if heur else None
    res["pfe_lorenz_size"] = len(lorenz_undominated(frontier, owa_scale))
    S_hat = guaranteed[-1] if guaranteed else S0

    # curvature and theoretical factor at lam_hat
    if lam_star > 0:
        gamma = ob.curvature(lam_hat)
        rho, lrho = rho_from_gamma(gamma)
        res["gamma"] = float(gamma)
        res["log10_rho"] = lrho

    # certificates
    t = time.perf_counter()
    cert = Certifier(inst, second_moment=second_moment)
    sampler = ForestSampler(inst) if mc_N else None
    res["time_cert_setup"] = time.perf_counter() - t

    t = time.perf_counter()
    res.update(_report("l0_", ob, cert, sampler, S0, f_lambda_evaluator(ob, 0), frontier, k, mc_N, seed))
    res.update(_report("lhat_", ob, cert, sampler, S_hat, f_lambda_evaluator(ob, lam_hat), frontier, k, mc_N, seed))
    for th in thetas:
        tag = "owa_%g_%g_" % (float(th[0]), float(th[1]))
        sel = owa_select(frontier, th, owa_scale)
        res.update(_report(tag, ob, cert, sampler, sel[0], owa_evaluator(ob, th, scale=owa_scale), frontier, k, mc_N, seed))
        res[tag + "max"] = float(max(owa_scale * sel[1], sel[2]))
        # Corollary 'owa-pareto-lorenz': the selection is Lorenz-undominated in P~
        # (guaranteed for u1 > u2 > 0, and for theta = (1, 0) with the lexicographic tie-breaking)
        res[tag + "lorenz_undominated"] = is_lorenz_undominated(sel, frontier, owa_scale)
        # ablation "single run of WGD versus PFE": F_theta of the single run at lam_hat
        res[tag + "single_G"] = float(owa_value(ob.mubar(S_hat), ob.cbar(S_hat), th, owa_scale))
    res["time_reports"] = time.perf_counter() - t

    # ablations
    if ablations:
        # plain versus lazy WGD at lam_hat
        ev = f_lambda_evaluator(ob, lam_hat)
        t = time.perf_counter(); s_plain, v_plain = wgd(ev, k); res["time_wgd_plain"] = time.perf_counter() - t
        res["n_eval_wgd_plain"] = ev.n_eval
        ev = f_lambda_evaluator(ob, lam_hat)
        t = time.perf_counter(); s_lazy, v_lazy = lazy_wgd(ev, k); res["time_wgd_lazy"] = time.perf_counter() - t
        res["n_eval_wgd_lazy"] = ev.n_eval
        res["lazy_same_value"] = v_plain == v_lazy
        # confidence weights (k-PP) versus margin weights
        obc = Objective(inst, costs=inst.costs_from_features(feature_cost), pseudo_weights="confidence")
        res["conf_degenerate"] = obc.N0 == 0
        if obc.N0 > 0:
            lc = obc.lambda_star()
            Sc, _ = wgd(f_lambda_evaluator(obc, Fraction(beta) * lc), k)
            cs = cert.certificates(Sc)
            res["conf_lambda_star_zero"] = lc == 0
            res["conf_mubar"] = float(ob.mubar(Sc))          # under the margin pseudo-error
            res["conf_cbar"] = float(ob.cbar(Sc))
            res["conf_delta0"] = float(cs["delta0"])
            res["conf_informative"] = bool(cs["informative"])
        # single run of WGD versus PFE: the single run gives one point of the frontier
        res["single_cbar"] = float(ob.cbar(S_hat))
        res["single_mubar"] = float(ob.mubar(S_hat))

    # GSD
    if strata is not None:
        lit_stratum = {lit: strata[inst.feature_of_var[abs(lit)]] for lit in inst.I}
        for tau in gsd_taus:
            g = gsd(ob, k, lit_stratum, J, M=gsd_M, tau=tau, lam_if_zero=gsd_lam_if_zero)
            tag = "gsd_%g_" % tau
            for l, cnt in g["composition"].items():
                res[tag + "n_I%d" % l] = cnt
            res[tag + "lambda_star_zero"] = g["lambda_star_tau"] == 0
            res[tag + "cbar"] = float(ob.cbar(g["S"]))
            res[tag + "mubar"] = float(ob.mubar(g["S"]))
            res[tag + "delta0"] = float(cert.certificates(g["S"])["delta0"])

    res["time_total"] = time.perf_counter() - t0
    return res


def run_dataset(rf, forest, X_instances, feature_cost, n_instances=100, progress=True, **kwargs):
    """Run `run_instance` on the first instances of X_instances with a strictly positive margin,
    until `n_instances` explainable instances are collected.  Returns a pandas DataFrame."""
    X_instances = np.asarray(X_instances, dtype=float)
    rows = []
    it = range(len(X_instances))
    if progress:
        try:
            from tqdm.auto import tqdm
            it = tqdm(it, desc="instances")
        except ImportError:
            pass
    for idx in it:
        r = run_instance(rf, forest, X_instances[idx], feature_cost, **kwargs)
        r["index"] = idx
        rows.append(r)
        if sum(1 for z in rows if z.get("skipped") is None) >= n_instances:
            break
    return pd.DataFrame(rows)


# ------------------------------------------------------------ single-instance study
def describe_literal(forest, lit, feature_names=None):
    """Readable form of a Boolean literal: +v means x_f > threshold, -v means x_f <= threshold."""
    if not hasattr(forest, "_var_info"):
        forest._var_info = {val[0]: key for key, val in forest.bina.items()}
    f1, thr = forest._var_info[abs(lit)]
    name = feature_names[f1 - 1] if feature_names is not None else "x%d" % f1
    return "%s %s %.4g" % (name, ">" if lit > 0 else "<=", thr)


def explain_instance_detail(rf, forest, x, feature_cost, k=5, beta=Fraction(1, 2), L=20,
                            sweep=(Fraction(1, 1000), Fraction(100)), sweep_L=20,
                            thetas=DEFAULT_THETAS, mc_N=10_000, feature_names=None, owa_norm="k", seed=0):
    """Full PPdE pipeline on ONE instance, keeping the explanations themselves.

    Returns None if the instance is not explainable; otherwise a dict with the instance data,
    lambda*, the PFE frontier [(mubar, cbar)], and for each method ('lambda=0', 'lambda_hat',
    'OWA(u1,u2)') the explanation (readable literals) and its measures."""
    inst = instance_from_forest(rf, forest, x)
    if inst.Delta <= 0:
        return None
    ob = Objective(inst, costs=inst.costs_from_features(feature_cost))
    if ob.N0 == 0:
        return None
    P = pfe(ob, k, beta=beta, L=L, sweep=sweep, sweep_L=sweep_L)
    owa_scale = ob.mubar_k_scale(k) if owa_norm == "k" else Fraction(1)
    cert = Certifier(inst)
    sampler = ForestSampler(inst)
    S0, _ = wgd(f_lambda_evaluator(ob, 0), k)
    guaranteed = [s for lam, s, _, h in P["outputs"] if not h and lam > 0]
    S_hat = guaranteed[-1] if guaranteed else S0
    methods = [("lambda=0", S0, f_lambda_evaluator(ob, 0)),
               ("lambda_hat", S_hat, f_lambda_evaluator(ob, P["lam_hat"]))]
    for th in thetas:
        methods.append(("OWA(%g,%g)" % (float(th[0]), float(th[1])), owa_select(P["frontier"], th, owa_scale)[0],
                        owa_evaluator(ob, th, scale=owa_scale)))
    expl = []
    for name, S, ev in methods:
        cs = cert.certificates(S)
        r, _, _ = certified_ratio(ev, S, [0, inst.full, S] + [t[0] for t in P["frontier"]], k)
        est, lo, hi, _, _ = monte_carlo_error(inst, S, N=mc_N, seed=seed, sampler=sampler)
        expl.append({"method": name,
                     "literals": [describe_literal(forest, l, feature_names) for l in inst.lits_of(S)],
                     "mubar": float(ob.mubar(S)), "cbar": float(ob.cbar(S)),
                     "markov": float(cs["markov"]), "cantelli": float(cs.get("cantelli", 1)),
                     "delta0": float(cs["delta0"]),
                     "log10_ratio_cert": None if r is None else _log10(r),
                     "mc_err": est, "mc_low": lo, "mc_high": hi})
    return {"c": inst.c, "Delta": float(inst.Delta), "m": inst.m, "Fc_size": len(inst.Fc),
            "I_size": len(inst.I), "n_bool": inst.n,
            "lambda_star": float(P["lambda_star"]), "lambda_star_zero": P["lambda_star"] == 0,
            "frontier": [(float(mu), float(c)) for _, mu, c in P["frontier"]],
            "outputs": [(float(lam), float(ob.mubar(s)), float(ob.cbar(s)), h) for lam, s, _, h in P["outputs"]],
            "explanations": expl}
