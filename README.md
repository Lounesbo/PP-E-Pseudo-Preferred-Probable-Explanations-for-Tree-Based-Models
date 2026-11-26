# PPδE — Pseudo-Preferred Probable Explanations for Tree-Based Models

Reference implementation of the paper:

> **Pseudo-Preferred Probable Explanations: OWA Selection Beyond Pareto for Tree-Based Models**
> Louenas Bounia, Assaad Zeghina, Malek Mouhoub
> Submitted to the ECML PKDD Journal Track.

PPδE computes abductive explanations of random forest predictions that are:

- **probable**: fixing the explanation keeps the forest's prediction with high probability;
- **preferred**: the explanation is aligned with user preferences, such as feature acquisition cost, actionability or fairness strata.

Evaluating the exact error of a tree ensemble is #P-hard. PPδE therefore makes two replacements:

- the threshold on the error becomes an additive cost penalty;
- the exact error becomes a **pseudo-error**, a weighted sum of the errors of the trees of the voting coalition, computable in polynomial time.

Every explanation is then **certified a posteriori** for the forest itself by two polynomial-time bounds:

- a **Markov** bound, from the first moment of the vote weight flipped inside the coalition;
- a **Cantelli** bound, from the second moment.

All quantities used by the optimization are computed **exactly**, with Python integers and `Fraction`s. The reason is that λ\* can be extremely small, and in floating point the cost term would vanish next to the pseudo-error.

---

## Contents

- [What is implemented](#what-is-implemented)
- [Installation](#installation)
- [Quick start](#quick-start)
- [Explaining a single instance](#explaining-a-single-instance)
- [Running the experiments](#running-the-experiments)
- [Output measures](#output-measures)
- [Tables, figures and report](#tables-figures-and-report)
- [Repository layout](#repository-layout)
- [Tests](#tests)
- [Conventions and limitations](#conventions-and-limitations)
- [Citation](#citation)
- [Authors](#authors)

---

## What is implemented

| Component | Paper | Code |
|---|---|---|
| Normalized pseudo-error μ̄ and normalized cost c̄ | Problem PPδE | `ppde_core.Objective.mubar`, `.cbar` |
| Layer normalization μ̄\_k = κ\_k · μ̄ | Section *Scale* | `Objective.mubar_k`, `.mubar_k_scale` |
| Objective f\_λ = μ̄ + λ c̄ and λ\* | Lemma *f-lambda* | `Objective.f`, `.lambda_star` |
| Curvature γ\_λ and Il'ev factor ρ | Lemma *curvature*, Fact *Il'ev* | `Objective.curvature`, `rho_from_gamma` |
| Weighted Greedy Descent (plain and lazy) | Algorithm WGD, Lemma *lazy* | `ppde_greedy.wgd`, `lazy_wgd` |
| Pareto Frontier Enumeration (guaranteed grid + heuristic sweep) | Algorithm PFE | `ppde_greedy.pfe` |
| Bivariate OWA, OWA-Select, Lorenz dominance | Section OWA | `ppde_owa.owa_value`, `owa_select`, `lorenz_undominated` |
| Anchored modular lower bounds and certified ratio | Proposition *anchored* | `ppde_owa.anchored_lower_bound`, `certified_ratio` |
| Generalized Stratified Descent (GSD) | Section GSD | `ppde_owa.gsd`, `gsd_weights` |
| Markov and Cantelli certificates for the whole forest | Proposition *certificates* | `ppde_certificates.Certifier` |
| Monte Carlo validation (Clopper–Pearson interval) | Section *Experiments* | `ppde_certificates.monte_carlo_error` |
| Exhaustive search and greedy baselines (supplementary comparison) | Supplementary material | `Algo_ga_gd_exact.py` |

---

## Installation

You need **Python ≥ 3.9**, because the code uses `math.lcm`.

```bash
git clone <this-repository>
cd <this-repository>
pip install numpy pandas scipy scikit-learn python-sat tqdm matplotlib
```

| Package | Used for |
|---|---|
| `numpy`, `pandas` | core computations and result tables |
| `scikit-learn` | random forests |
| `scipy` | Clopper–Pearson intervals |
| `python-sat` | imported by `my_tree.py` / `my_forest.py` |
| `tqdm` | progress bars |
| `matplotlib` | figures in `ppde_report.py` |

A LaTeX distribution (`latexmk` or `pdflatex`) is optional. It is only needed to compile the PDF report.

---

## Quick start

```python
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from ppde_experiments import train_forest, random_feature_costs, run_dataset

X, y = load_breast_cancer(return_X_y=True)
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.3, random_state=0)

# Random forest; numerical features are binarized by the thresholds of the trees
rf, forest = train_forest(X_tr, y_tr, n_trees=50, max_depth=6, seed=0)

# Cost of each original feature, drawn uniformly in {1, ..., 5}
costs = random_feature_costs(X_tr.shape[1], seed=0)

# Full pipeline on the first 100 explainable test instances, with k = 5
df = run_dataset(rf, forest, X_te, costs, n_instances=100, k=5)

print(df[["lambda_star_zero", "pfe_size", "l0_cbar", "owa_0.5_0.5_cbar",
          "l0_delta0", "owa_0.5_0.5_delta0", "time_total"]].describe())
```

Each row of `df` is one instance, and each column is one measure of the experimental protocol (see [Output measures](#output-measures)).

`run_dataset` skips two kinds of instances; their `skipped` column says why:

- `"tie"`: the vote is tied (Δ\_x ≤ 0);
- `"no_error"`: no tree of the coalition can err.

---

## Explaining a single instance

`explain_instance_detail` runs the whole pipeline on one instance. It keeps the explanations themselves, written as readable literals such as `age > 35.5`.

```python
from ppde_experiments import explain_instance_detail

det = explain_instance_detail(rf, forest, X_te[0], costs, k=5,
                              feature_names=load_breast_cancer().feature_names)

print("lambda* =", det["lambda_star"], "| frontier size:", len(det["frontier"]))
for e in det["explanations"]:
    print(f'{e["method"]:12s} cbar={e["cbar"]:.3f}  delta0={e["delta0"]:.3f}  '
          f'MC error={e["mc_err"]:.3f} [{e["mc_low"]:.3f}, {e["mc_high"]:.3f}]')
    for lit in e["literals"]:
        print("    ", lit)
```

The methods compared are:

| Method | Description |
|---|---|
| `lambda=0` | WGD on the pseudo-error only |
| `lambda_hat` | WGD at λ̂ = β·λ\* (guaranteed regime; only when λ\* > 0) |
| `OWA(1/2,1/2)`, `OWA(3/4,1/4)`, `OWA(1,0)` | OWA-Select on the PFE frontier |

### Using the building blocks directly

```python
from fractions import Fraction
from ppde_model import instance_from_forest
from ppde_core import Objective
from ppde_greedy import pfe, wgd, f_lambda_evaluator
from ppde_owa import owa_select
from ppde_certificates import Certifier

inst = instance_from_forest(rf, forest, X_te[0])              # explanation task
ob   = Objective(inst, costs=inst.costs_from_features(costs))

P   = pfe(ob, k=5)                                             # Pareto frontier
sel = owa_select(P["frontier"], (Fraction(1, 2), Fraction(1, 2)), ob.mubar_k_scale(5))
S   = sel[0]                                                   # bitmask over inst.I

cs = Certifier(inst).certificates(S)
print("Markov:", float(cs["markov"]), "Cantelli:", float(cs["cantelli"]),
      "certified delta0:", float(cs["delta0"]))
print("literals:", inst.lits_of(S))
```

### Generalized Stratified Descent

GSD needs actionability **strata**. A stratum maps each original feature to a level in `1..J`, where `1` is the least preferred level. Pass them to `run_instance` or `run_dataset`:

```python
strata = {j + 1: 2 for j in range(X_tr.shape[1])}   # feature (1-based) -> stratum
strata[1] = 1                                        # e.g. a sensitive feature

df = run_dataset(rf, forest, X_te, costs, k=5, strata=strata, J=3,
                 gsd_taus=(0, 0.25, 0.5, 0.75, 1), gsd_M=10, gsd_lam_if_zero=1)
```

The parameter τ moves the preference model:

- τ = 1 is purely quantitative;
- τ = 0 is lexicographic over the strata.

When λ\*\_τ = 0, the strata play no role unless `gsd_lam_if_zero` is set. This setting is a heuristic, with no guarantee.

---

## Running the experiments

### Datasets

`ppde_data.py` loads binary classification benchmarks. It follows the preprocessing of Audemard et al. (IJCAI 2022):

- categorical features are encoded as integers;
- numerical features are kept as they are and binarized by the thresholds of the trees;
- rows with missing values are dropped.

```python
from ppde_data import load_dataset
X, y, names, categorical, strata = load_dataset("compas", data_dir="data")
```

Put the CSV files in `data/`. Some datasets also have an OpenML id and are downloaded automatically when the CSV is missing. To add a benchmark, add an entry to `DATASETS` with these fields:

| Field | Required | Meaning |
|---|---|---|
| `csv` | yes | file name in `data/` |
| `target` | yes | class column |
| `positive` | yes | value mapped to class 1 |
| `openml` | no | OpenML id, used when the CSV is missing |
| `drop` | no | columns to remove |
| `strata` | no | actionability strata, for GSD |

The `demo` entry (scikit-learn's breast cancer data) is always available. Use it to check your installation.

### Main parameters of `run_instance` / `run_dataset`

| Parameter | Default | Meaning |
|---|---|---|
| `k` | `5` | maximal size of the explanation |
| `beta` | `1/2` | λ̂ = β·λ\* |
| `L` | `20` | size of the guaranteed λ grid in PFE |
| `sweep`, `sweep_L` | `(1e-3, 1e2)`, `20` | heuristic geometric sweep, used when λ\* = 0 |
| `thetas` | `(½,½), (¾,¼), (1,0)` | OWA weightings |
| `owa_norm` | `"k"` | OWA on (μ̄\_k, c̄) (`"k"`) or on (μ̄, c̄) (`"1"`) |
| `mc_N` | `10_000` | Monte Carlo samples; `0` disables validation |
| `second_moment` | `True` | computes the Cantelli certificate |
| `ablations` | `True` | plain vs lazy WGD, margin vs confidence weights, single run vs PFE |
| `strata`, `J`, `gsd_taus`, `gsd_M`, `gsd_lam_if_zero` | `None`, `3`, … | GSD |

### Exhaustive comparison (supplementary material)

`Algo_ga_gd_exact.py` contains three methods. They work on the CNF encodings of the trees and can be used on small instances, where enumerating all subsets of size at most k is feasible:

- `exact_search`: brute-force optimum over all subsets of size at most k;
- `greedy_ascent` and `greedy_descent`: greedy baselines;
- `curvature`: the curvature of the pseudo-error.

---

## Output measures

The measures are grouped by prefix. The prefix `<m>` stands for one of `l0_`, `lhat_`, `owa_0.5_0.5_`, `owa_0.75_0.25_` or `owa_1_0_`.

| Column(s) | Meaning |
|---|---|
| `n_bool`, `m`, `Fc_size`, `I_size`, `Delta`, `c` | size of the task: Booleans, trees, voting coalition F\_c, candidate set I, margin Δ\_x, predicted class |
| `lambda_star`, `log10_lambda_star`, `lambda_star_zero` | regime of the guarantees |
| `gamma`, `log10_rho` | curvature at λ̂ and theoretical approximation factor (when λ\* > 0) |
| `pfe_size`, `pfe_lorenz_size`, `pfe_cbar_min/max`, `pfe_heuristic` | PFE frontier |
| `differs_from_lambda0`, `differs_from_lambda0_heuristic` | whether the cost changes the explanation |
| `<m>size`, `<m>mubar`, `<m>cbar` | the explanation of each method |
| `<m>markov`, `<m>cantelli`, `<m>delta0`, `<m>informative` | certificates and certified level δ₀ = 1 − min(1, bound) |
| `<m>G`, `<m>log10_ratio_cert_ext`, `<m>log10_ratio_cert_all` | objective value and certified ratio G(S)/LB, with anchors {∅, I} or all frontier points |
| `<m>mc_err`, `<m>mc_low`, `<m>mc_high`, `<m>cert_holds` | Monte Carlo estimate, 95 % Clopper–Pearson interval, and whether the certificate is consistent with it |
| `owa_*_max`, `owa_*_lorenz_undominated`, `owa_*_single_G` | OWA criteria, Lorenz check, single WGD run vs PFE |
| `time_wgd_plain/lazy`, `n_eval_wgd_plain/lazy`, `lazy_same_value` | plain vs lazy WGD |
| `conf_*` | ablation with confidence pseudo-weights (instead of margin weights) |
| `gsd_<τ>_n_I<l>`, `gsd_<τ>_cbar`, `gsd_<τ>_mubar`, `gsd_<τ>_delta0` | GSD composition per stratum |
| `time_setup`, `time_pfe`, `time_reports`, `time_total` | running times (s) |

---

## Tables, figures and report

`ppde_report.py` turns the DataFrames into three kinds of output:

- **booktabs LaTeX tables**: `table_regime`, `table_quality`, `table_ablations`, `table_gsd`, `table_scalability`, `table_single`, `table_datasets`;
- **PDF figures**: `fig_single_frontier`, `fig_delta0`, `fig_cost_tradeoff`, `fig_scalability`;
- **a compiled report**, built by `build_report`.

```python
import os
from ppde_report import table_regime, table_quality, table_ablations, fig_delta0, build_report

os.makedirs("out", exist_ok=True)
t1 = table_regime(df, "out/regime.tex", "demo")
t2 = table_quality(df, "out/quality.tex", "demo")
t3 = table_ablations(df, "out/ablations.tex", "demo")
f1 = fig_delta0(df, "out/delta0.pdf")
build_report("out", "PPdE on Demo", [t1, t2, t3], [f1])
```

The tables use the macros `\PPdE`, `\Fc`, `\mubar`, `\cbar` and `\Paretotilde`. They are defined in the report preamble (`ppde_report.PREAMBLE`).

---

## Repository layout

```
ppde_model.py         explanation task: trees as terms, coalition F_c, margin, candidate set I
ppde_core.py          exact pseudo-error, normalized criteria, lambda*, curvature, rho
ppde_greedy.py        evaluators, plain / lazy WGD, PFE
ppde_owa.py           OWA, OWA-Select, Lorenz dominance, anchored lower bounds, GSD
ppde_certificates.py  Markov / Cantelli certificates, Monte Carlo validation
ppde_experiments.py   high-level pipeline: train_forest, run_instance, run_dataset, explain_instance_detail
ppde_data.py          loading and preprocessing of the benchmarks
ppde_report.py        LaTeX tables, PDF figures, PDF report
test_ppde.py          correctness checks against brute force
Algo_ga_gd_exact.py   exhaustive search and greedy baselines (supplementary comparison)
my_tree.py            decision trees and binarization
my_forest.py          random forests and binarization
encoding_CNF.py       CNF encodings used by my_tree / my_forest
timeout.py            timeout context manager
```

`my_tree.py`, `my_forest.py`, `encoding_CNF.py` and `timeout.py` are general utilities for trees and forests. PPδE only uses them to:

- convert scikit-learn trees;
- binarize instances (`forest.bina`, `binarized_instance`);
- obtain the direct reason, which gives the candidate set I.

Their SAT-based methods (`find_sufficient_reason`, `find_minimal_reason`, …) are not used by PPδE. Some of them need external solvers that are not shipped here.

### Code files in detail

The modules depend on each other in this order:

```
ppde_model  →  ppde_core  →  ppde_greedy  →  ppde_owa
                    └──────→  ppde_certificates
all of them  →  ppde_experiments  →  ppde_report
```

#### `ppde_model.py`: the explanation task

- **`Term`**: a leaf seen as a conjunction of literals over the n Booleans. It is stored as two bitmasks (positive and negative literals), plus two masks relative to I:
  - `a_mask`: the literals of I that conflict with the leaf;
  - `b_mask`: the literals of I that appear in the leaf.
- **`PPDEInstance`**: everything about one instance x:
  - the binarized instance;
  - the trees as lists of terms;
  - the vote weights α\_i and the prediction c;
  - the voting coalition F\_c and the margin Δ\_x;
  - the candidate set I (by default, the union of the decision paths of x in F\_c);
  - the misclassifying leaves of each tree of F\_c.

  It also provides the bitmask utilities `mask_of`, `lits_of` and `size`, and `costs_from_features`.
- **`instance_from_forest`**: builds a `PPDEInstance` from a scikit-learn `RandomForestClassifier` and the forest structure of `my_forest.py`. It also stores the confidence of each tree at x, which the ablation uses.

#### `ppde_core.py`: exact pseudo-error and regime

- **`Objective`**: for a set S ⊆ I, encoded as a bitmask, it computes the pseudo-error exactly. It uses the integer quantity N(S) = Σ\_t ω′\_t 2^(D − |t| + |t ∩ S|), summed over the misclassifying leaves t consistent with S.
  - `mubar`: the normalized pseudo-error, with a cache.
  - `cbar`: the normalized cost.
  - `f`: f\_λ.
  - `mubar_k` and `mubar_k_scale`: the layer normalization μ̄\_k.
  - `N_remove_all`: computes N(S ∖ {j}) for every j in one vectorized pass. This is what makes WGD fast.
  - `lambda_star`: λ\* of Lemma *f-lambda*. It also accepts the costs of GSD.
  - `curvature`: γ\_λ.
- **Pseudo-weights**: `"margin"` (ω\_i = α\_i, the default), `"confidence"` (ω\_i = 1 − P\_i, for the ablation), or an explicit list.
- **`rho_from_gamma`**: the Il'ev factor ρ = (e^p − 1)/p with p = γ/(1 − γ), returned in log₁₀ when it overflows.

#### `ppde_greedy.py`: WGD and PFE

- **`Evaluator`**: an exact evaluator of any objective G(μ̄, c̄), with `value` and `values_removed`. It counts the evaluations.
- **The two objectives**:
  - `f_lambda_evaluator`: f\_λ, with an integer fast path;
  - `owa_evaluator`: F\_θ on (a·μ̄, c̄).
- **`wgd`**: plain WGD. It starts from I and removes, at each step, the literal whose removal degrades G the least, until |S| = k. Ties go to the smallest position.
- **`lazy_wgd`**: lazy WGD (Lemma *lazy*). Stale marginal increases are kept as lower bounds in a heap and refreshed in batches. It requires G to be supermodular.
- **`pfe`**: Pareto Frontier Enumeration.
  - When λ\* > 0, it runs WGD on a geometric grid of L values in [10⁻³λ̂, λ̂], with λ̂ = βλ\*. This part is guaranteed.
  - When λ\* = 0, it runs WGD at λ = 0 and on a heuristic sweep in [10⁻³, 10²].
  - It returns the non-dominated points as the frontier P̃.
- **`lambda_grid`, `non_dominated`**: helpers.

#### `ppde_owa.py`: OWA, Lorenz, lower bounds and GSD

- **`owa_value`, `owa_select`**: the bivariate OWA F\_θ = u₁ max + u₂ min, and its argmin over P̃. For θ = (1, 0), ties are broken lexicographically on (max, sum).
- **`lorenz_vector`, `lorenz_dominates`, `lorenz_undominated`, `is_lorenz_undominated`**: Lorenz dominance on (max, sum).
- **`anchored_lower_bound`**: the two modular lower bounds anchored at a set X (Proposition *anchored*), minimized in closed form over |S| ≤ k with O(|I|) evaluations.
- **`certified_ratio`**: G(S)/LB, where LB is the best bound over a list of anchors.
- **`gsd_weights`, `gsd`**: Generalized Stratified Descent.
  - The weights are w\_τ(x\_i) = M^((1−τ)(J−l)) · w\_l for a literal of stratum I\_l.
  - GSD then runs WGD on f\_{λ,τ}, with λ = λ\*\_τ/2.
  - It returns the explanation and its composition per stratum.

#### `ppde_certificates.py`: certificates and Monte Carlo

- **`Certifier`**: precomputes the compatible pairs of misclassifying leaves of F\_c.
  - `first_moment`: m(S) = Σ α\_i ε\_i(S).
  - `second_moment_raw`: E[Z²], computed by pairing compatible leaves.
  - `certificates`: Markov m/Δ\_x and Cantelli v/(v + (Δ\_x − m)²), each capped at 1. It also returns the best bound, the certified level δ₀ and whether the certificate is informative.

  Everything is exact. Memory and time are quadratic in the number of misclassifying leaves.
- **`ForestSampler`**: evaluates the forest on many Boolean vectors at once, vectorized.
- **`monte_carlo_error`**: estimates the true error of S from N uniform completions of x\_S, with a Clopper–Pearson interval. It is used only to check the certificates.

#### `ppde_experiments.py`: the pipeline

- **`train_forest`**: trains the scikit-learn random forest and builds its tree structure.
- **`random_feature_costs`**: draws uniform costs in {1, …, 5} per original feature.
- **`run_instance`**: the whole pipeline on one instance. It returns a flat dictionary of measures, in this order:
  1. λ\*;
  2. PFE;
  3. λ = 0 vs λ̂;
  4. curvature;
  5. certificates, anchored ratios and Monte Carlo for each method;
  6. OWA-Select and the Lorenz check;
  7. ablations;
  8. GSD.
- **`run_dataset`**: runs `run_instance` until `n_instances` explainable instances are collected, and returns a pandas DataFrame.
- **`explain_instance_detail`, `describe_literal`**: the same pipeline on one instance, keeping the explanations as readable literals.

#### `ppde_data.py`: benchmarks

- **`DATASETS`**: one entry per benchmark, with the CSV or OpenML id, target, positive class, dropped columns and strata.
- **`load_dataset`**: returns X, y (0/1), the feature names, the categorical columns and the strata.

#### `ppde_report.py`: tables, figures and report

- **Tables**: booktabs tables for regime, quality, ablations, GSD, scalability, a single instance and the cross-dataset summary.
- **Figures**: single-instance frontier, δ₀ boxplots, cost trade-off and scalability.
- **`build_report`**: gathers everything in a LaTeX document and compiles it, if LaTeX is installed.

#### `test_ppde.py`: tests

Brute-force checks of every exact quantity and every guarantee (see [Tests](#tests)).

#### `Algo_ga_gd_exact.py`: exhaustive comparison

This file holds a simple, independent implementation on the CNF encodings of the trees. It is used for the supplementary comparison with the optimum:

- `M_s`, `mu_forest`, `epsilon_forest`: the pseudo-error;
- `exact_search`: the brute-force optimum over |S| ≤ k;
- `greedy_ascent` and `greedy_descent`: greedy baselines;
- `curvature`: the curvature.

#### Utilities

- **`my_tree.py`**: the decision tree and node classes, conversion from scikit-learn (`from_DecisionTreeClassifier`), binarization by thresholds, decision paths and CNF/DNF encodings.
- **`my_forest.py`**: the forest class. It builds the global binarization `bina` (feature, threshold) → Boolean, and provides `binarized_instance`, `find_direct_reason` (the candidate set I) and the CNF encodings.
- **`encoding_CNF.py`**: cardinality encodings (sequential counter, totalizer, parallel counter) and the Tseytin transformation, used by the CNF encodings of the forest.
- **`timeout.py`**: a `signal.alarm`-based timeout context manager.

---

## Tests

```bash
python test_ppde.py      # about one minute
```

The test script runs four checks:

1. **Running example of the paper.** It checks the exact values of μ̄, c̄, λ\*, γ and of the Markov and Cantelli bounds.
2. **Random small forests, against brute-force enumeration of {0,1}ⁿ.** It checks:
   - the exact pseudo-error, the first moment and the validity of the certificates;
   - that plain WGD and lazy WGD reach the same value;
   - that the integer fast path of WGD equals the generic `Fraction` path;
   - that the anchored bounds never exceed the true optimum, with both μ̄ and μ̄\_k;
   - the supermodularity of the OWA objective;
   - that OWA-Select returns a Lorenz-undominated element.
3. **Monte Carlo.** The Clopper–Pearson interval contains the exact error of the running example.
4. **Lorenz dominance.** Elementary cases.

---

## Conventions and limitations

- **Random forests, binary classification.** Classes must be `{0, 1}`, and votes have equal weights 1/m.
- **Distribution.** Errors, certificates and Monte Carlo estimates are all computed under the uniform distribution over the binarized Booleans {0,1}ⁿ, as in the paper.
- **Literals.** `+v` means `x[feature] > threshold`, the right branch in scikit-learn. `−v` means `x[feature] <= threshold`.
- **Explanations** are bitmasks over the positions of `inst.I`. Use `inst.lits_of(S)` and `describe_literal` to read them.
- **Costs** are given per original feature. A binarized literal inherits the cost of its feature.
- **λ\* = 0 is frequent in practice.** In that case PFE falls back on a heuristic sweep of λ, with no guarantee. Its outputs are still certified a posteriori.
- **Complexity of the Cantelli certificate.** Its memory and time are quadratic in the number of misclassifying leaves of the coalition. For very large forests, use `second_moment=False` to keep only the Markov certificate.
- **Exact integers in NumPy.** Exact values are stored in `int64`. Leaf terms are bounded by 2^D, where D is the maximal leaf depth, so moderate depths are safe. The protocol uses depth 6, and scalability goes up to depth 8.
