"""
ppde_data.py -- Loading and preprocessing of the benchmarks (binary classification).

Preprocessing as in Audemard et al. (IJCAI 2022): categorical features are encoded as integers,
numerical features are kept as they are and are binarized on the fly by the thresholds of the trees
(this is done by `my_forest.decision_forest`, not here).  Rows with missing values are dropped.

Each dataset is described in DATASETS by
    csv      : file name in `data_dir` (used first if it exists),
    openml   : OpenML data_id (used if the CSV is missing; needs internet),
    target   : name of the class column,
    positive : value of the target mapped to class 1 (all other values -> 0),
    drop     : columns to remove (identifiers, leaks, ...),
    strata   : optional actionability strata {column name: 1..J} (1 = least preferred);
               columns not listed get `default_stratum`.
Adapt the entries to your own files: the column names below follow the usual versions of the
benchmarks, check them against your CSVs.
"""

import os
import numpy as np
import pandas as pd

DATASETS = {
    # sklearn dataset, always available: used to test the notebook
    "demo": dict(sklearn="breast_cancer"),
    "compas": dict(csv="compas.csv", target="two_year_recid", positive=1,
                   drop=["id", "name", "first", "last", "c_case_number", "dob"],
                   strata={"sex": 1, "race": 1, "age": 1, "age_cat": 1,
                           "priors_count": 3, "juv_fel_count": 2, "juv_misd_count": 2,
                           "juv_other_count": 2, "c_charge_degree": 2},
                   default_stratum=2),
    "adult": dict(csv="adult.csv", openml=1590, target="class", positive=">50K", drop=["fnlwgt"]),
    "bank": dict(csv="bank.csv", openml=1461, target="Class", positive="2"),
    "heart": dict(csv="heart.csv", openml=53, target="class", positive="present"),
    "placement": dict(csv="placement.csv", target="status", positive="Placed",
                      drop=["sl_no", "salary"]),
    "spambase": dict(csv="spambase.csv", openml=44, target="class", positive="1"),
}


def _raw(name, data_dir):
    cfg = DATASETS[name]
    if "sklearn" in cfg:
        from sklearn.datasets import load_breast_cancer
        d = load_breast_cancer(as_frame=True)
        df = d.frame.copy()
        return df, "target", 1
    path = os.path.join(data_dir, cfg["csv"]) if cfg.get("csv") else None
    if path and os.path.exists(path):
        df = pd.read_csv(path)
    elif cfg.get("openml") is not None:
        from sklearn.datasets import fetch_openml
        df = fetch_openml(data_id=cfg["openml"], as_frame=True, parser="auto").frame
    else:
        raise FileNotFoundError("put %s in %s (or give an OpenML id in DATASETS)" % (cfg.get("csv"), data_dir))
    return df, cfg["target"], cfg["positive"]


def load_dataset(name, data_dir="data"):
    """Returns X (DataFrame of numbers), y (0/1 array), feature names, categorical columns,
    and the strata {1-based feature index: stratum} if the dataset defines them (else None)."""
    cfg = DATASETS[name]
    df, target, positive = _raw(name, data_dir)
    df = df.drop(columns=[c for c in cfg.get("drop", []) if c in df.columns])
    df = df.dropna().reset_index(drop=True)
    y_raw = df.pop(target)
    y = (y_raw.astype(str).str.strip() == str(positive)).astype(int).to_numpy()
    if y.min() == y.max():
        raise ValueError("%s: the positive value %r gives a single class" % (name, positive))
    categorical = []
    for col in df.columns:
        if not pd.api.types.is_numeric_dtype(df[col]) or pd.api.types.is_bool_dtype(df[col]):
            df[col] = pd.Categorical(df[col].astype(str)).codes      # categorical -> integers
            categorical.append(col)
    X = df.astype(float)
    names = list(X.columns)
    strata = None
    if cfg.get("strata"):
        dflt = cfg.get("default_stratum", 2)
        strata = {j + 1: cfg["strata"].get(c, dflt) for j, c in enumerate(names)}
    return X, y, names, categorical, strata
