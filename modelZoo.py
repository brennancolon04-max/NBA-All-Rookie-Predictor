"""
modelZoo.py

Model definitions for the NBA all-rookie project.

Two tasks are supported:
    "binary" - was the rookie on an all-rookie team (TARGET_ALL_ROOKIE)
    "share"  - predict the rookie's all-rookie vote share (TARGET_VOTE_SHARE)

Every model is wrapped in the same preprocessing pipeline (fit on training
data only, so nothing leaks from validation/test folds):
    inf -> NaN -> median impute -> winsorize (1st/99th pct) ->
    drop near-duplicate features -> standardize -> model

Method notes
    Linear Regression : OLS for "share"; unpenalized logistic regression for "binary"
    LASSO             : L1 linear model for "share"; L1 logistic regression for "binary"
    LDA / RDA         : classifiers, so "binary" only. RDA = regularized QDA (sklearn reg_param)
    BART              : needs `pip install pymc pymc-bart` (optional, slow, see class docstring)
    XGBoost / LightGBM: need `pip install xgboost lightgbm` (optional)
"""

import importlib.util
import warnings
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Optional

import joblib
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.discriminant_analysis import (
    LinearDiscriminantAnalysis,
    QuadraticDiscriminantAnalysis,
)
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Lasso, LinearRegression, LogisticRegression
from sklearn.model_selection import GridSearchCV, GroupKFold
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", message="Variables are collinear")

RANDOM_STATE = 42
TASK_BINARY = "binary"
TASK_SHARE = "share"
TASK_LABELS = {
    TASK_BINARY: "Binary classification (all-rookie team or not)",
    TASK_SHARE: "Vote share regression",
}


# --------------------------------------------------------------------------- #
# Preprocessing transformers (defined here so saved models can be unpickled)
# --------------------------------------------------------------------------- #
class InfToNan(BaseEstimator, TransformerMixin):
    """Ratios against a near-zero league average can be +/-inf; treat as missing."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        X = np.array(X, dtype=float, copy=True)
        X[~np.isfinite(X)] = np.nan
        return X


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clip each column to its [lower, upper] percentile range seen in training."""

    def __init__(self, lower=1.0, upper=99.0):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lower, axis=0)
        self.hi_ = np.nanpercentile(X, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


class CorrelationFilter(BaseEstimator, TransformerMixin):
    """Drop constant columns, then one of every pair with |corr| > threshold."""

    def __init__(self, threshold=0.95):
        self.threshold = threshold

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        keep = np.where(X.std(axis=0) > 1e-12)[0]
        corr = np.abs(np.corrcoef(X[:, keep], rowvar=False))
        corr = np.nan_to_num(corr)
        dropped = set()
        for i in range(len(keep)):
            if i in dropped:
                continue
            for j in range(i + 1, len(keep)):
                if j not in dropped and corr[i, j] > self.threshold:
                    dropped.add(j)
        self.keep_ = np.array([k for idx, k in enumerate(keep) if idx not in dropped])
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)[:, self.keep_]


# --------------------------------------------------------------------------- #
# BART (optional dependency: pymc + pymc-bart)
# --------------------------------------------------------------------------- #
class _BART(BaseEstimator):
    """
    Bayesian additive regression trees through pymc-bart.

    Binary: Bernoulli likelihood with a logit link. Share: Normal likelihood.
    Prediction is the posterior mean over draws. This is the slowest model by a
    wide margin, so tuning is not offered for it.
    """

    def __init__(self, binary=False, m=50, draws=500, tune=500, chains=2,
                 random_state=RANDOM_STATE):
        self.binary = binary
        self.m = m
        self.draws = draws
        self.tune = tune
        self.chains = chains
        self.random_state = random_state

    def fit(self, X, y):
        import pymc as pm
        import pymc_bart as pmb

        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        with pm.Model():
            mu = pmb.BART("mu", X, y.astype(float), m=self.m)
            if self.binary:
                pm.Bernoulli("y", p=pm.math.sigmoid(mu), observed=y.astype(int))
            else:
                sigma = pm.HalfNormal("sigma", 1.0)
                pm.Normal("y", mu=mu, sigma=sigma, observed=y.astype(float))
            self.idata_ = pm.sample(
                draws=self.draws, tune=self.tune, chains=self.chains, cores=1,
                random_seed=self.random_state, progressbar=False,
                compute_convergence_checks=False,
            )
        return self

    def _draws(self, X):
        import pymc_bart as pmb

        X = np.asarray(X, dtype=float)
        n = X.shape[0]
        rng = np.random.default_rng(self.random_state)
        size = 100 if n != 100 else 101  # keep draws axis distinguishable from rows
        out = np.asarray(pmb.predict(self.idata_, rng, X, size=size))
        if out.shape[-1] != n:
            axes = [i for i, s in enumerate(out.shape) if s == n]
            if not axes:
                raise RuntimeError(f"Unexpected pymc_bart.predict output shape {out.shape}")
            out = np.moveaxis(out, axes[-1], -1)
        return out.reshape(-1, n)

    def predict(self, X):
        d = self._draws(X)
        if self.binary:
            d = 1.0 / (1.0 + np.exp(-d))
        return d.mean(axis=0)

    def predict_proba(self, X):
        p = self.predict(X)
        return np.column_stack([1 - p, p])


# --------------------------------------------------------------------------- #
# Model registry
# --------------------------------------------------------------------------- #
def _l1_logit(C=0.1):
    """L1 logistic regression. scikit-learn 1.8 deprecated `penalty` in favor of l1_ratio."""
    import sklearn

    major, minor = (int(x) for x in sklearn.__version__.split(".")[:2])
    if (major, minor) >= (1, 8):
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=5000,
                                  random_state=RANDOM_STATE)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000,
                              random_state=RANDOM_STATE)


def _xgb(task):
    from xgboost import XGBClassifier, XGBRegressor

    kw = dict(n_estimators=300, learning_rate=0.05, max_depth=3, subsample=0.8,
              colsample_bytree=0.8, n_jobs=-1, random_state=RANDOM_STATE, verbosity=0)
    if task == TASK_BINARY:
        return XGBClassifier(eval_metric="logloss", **kw)
    return XGBRegressor(**kw)


def _lgbm(task):
    from lightgbm import LGBMClassifier, LGBMRegressor

    kw = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=20,
              subsample=0.8, subsample_freq=1, colsample_bytree=0.8, n_jobs=-1,
              random_state=RANDOM_STATE, verbose=-1)
    return LGBMClassifier(**kw) if task == TASK_BINARY else LGBMRegressor(**kw)


@dataclass
class ModelSpec:
    key: str
    label: str
    build: Callable[[str], Optional[object]]   # task -> estimator (None = not applicable)
    grid: Callable[[str], Optional[dict]]      # task -> param grid (None = nothing to tune)
    requires: tuple = ()                       # importable module names
    install: str = ""
    corr_threshold: float = 0.9   # 0.95 let near-duplicate columns wreck unpenalized logistic/OLS
    binary_note: str = ""
    tasks: tuple = (TASK_BINARY, TASK_SHARE)


def _g(d):
    return lambda task: d


SPECS = [
    ModelSpec(
        "linreg", "Linear Regression",
        build=lambda t: LogisticRegression(C=1e6, max_iter=5000, random_state=RANDOM_STATE)
        if t == TASK_BINARY else LinearRegression(),
        grid=_g(None),
        binary_note="logistic regression, unpenalized",
    ),
    ModelSpec(
        "knn", "KNN",
        build=lambda t: KNeighborsClassifier(n_neighbors=15, weights="distance")
        if t == TASK_BINARY else KNeighborsRegressor(n_neighbors=15, weights="distance"),
        grid=_g({"model__n_neighbors": [5, 10, 20, 40],
                 "model__weights": ["uniform", "distance"]}),
    ),
    ModelSpec(
        "lasso", "LASSO",
        build=lambda t: _l1_logit(0.1) if t == TASK_BINARY else Lasso(alpha=0.001, max_iter=50000),
        grid=lambda t: {"model__C": [0.01, 0.03, 0.1, 0.3, 1.0]} if t == TASK_BINARY
        else {"model__alpha": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2]},
        binary_note="L1 logistic regression",
    ),
    ModelSpec(
        "lda", "LDA",
        build=lambda t: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        grid=_g(None),
        binary_note="binary only",
        tasks=(TASK_BINARY,),
    ),
    ModelSpec(
        "rda", "RDA",
        build=lambda t: QuadraticDiscriminantAnalysis(reg_param=0.5),
        grid=_g({"model__reg_param": [0.1, 0.3, 0.5, 0.7, 0.9, 0.97]}),
        binary_note="binary only, regularized QDA",
        tasks=(TASK_BINARY,),
    ),
    ModelSpec(
        "svm", "SVM",
        build=lambda t: SVC(kernel="rbf", C=1.0, probability=True, random_state=RANDOM_STATE)
        if t == TASK_BINARY else SVR(kernel="rbf", C=1.0, epsilon=0.02),
        grid=_g({"model__C": [0.1, 1.0, 10.0], "model__gamma": [0.003, "scale", 0.03]}),
    ),
    ModelSpec(
        "nn", "Neural network",
        build=lambda t: MLPClassifier(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=1000,
                                      early_stopping=True, random_state=RANDOM_STATE)
        if t == TASK_BINARY else
        MLPRegressor(hidden_layer_sizes=(64, 32), alpha=1e-2, max_iter=1000,
                     early_stopping=True, random_state=RANDOM_STATE),
        grid=_g({"model__hidden_layer_sizes": [(32,), (64, 32)],
                 "model__alpha": [1e-3, 1e-2, 1e-1]}),
    ),
    ModelSpec(
        "rf", "Random Forest",
        build=lambda t: RandomForestClassifier(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                                               random_state=RANDOM_STATE)
        if t == TASK_BINARY else
        RandomForestRegressor(n_estimators=300, min_samples_leaf=2, n_jobs=-1,
                              random_state=RANDOM_STATE),
        grid=_g({"model__max_features": ["sqrt", 0.3], "model__min_samples_leaf": [1, 3, 5]}),
        corr_threshold=0.99,
    ),
    ModelSpec(
        "xgb", "XGBoost", build=_xgb,
        grid=_g({"model__max_depth": [2, 3, 5], "model__learning_rate": [0.03, 0.1],
                 "model__n_estimators": [200, 400]}),
        requires=("xgboost",), install="pip install xgboost", corr_threshold=0.99,
    ),
    ModelSpec(
        "lgbm", "LightGBM", build=_lgbm,
        grid=_g({"model__num_leaves": [7, 15, 31], "model__learning_rate": [0.03, 0.1],
                 "model__n_estimators": [200, 400]}),
        requires=("lightgbm",), install="pip install lightgbm", corr_threshold=0.99,
    ),
    ModelSpec(
        "bart", "BART",
        build=lambda t: _BART(binary=(t == TASK_BINARY)),
        grid=_g(None),
        requires=("pymc", "pymc_bart"), install="pip install pymc pymc-bart",
        corr_threshold=0.99,
        binary_note="slow; no CV tuning",
    ),
]
SPEC_BY_KEY = {s.key: s for s in SPECS}


def applies_to(spec: ModelSpec, task: str) -> bool:
    return task in spec.tasks


def is_available(spec: ModelSpec) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in spec.requires)


def build_pipeline(spec: ModelSpec, task: str) -> Pipeline:
    if not applies_to(spec, task):
        raise ValueError(f"{spec.label} does not apply to the '{task}' task.")
    model = spec.build(task)
    return Pipeline([
        ("clean", InfToNan()),
        ("impute", SimpleImputer(strategy="median")),
        ("clip", Winsorizer(1.0, 99.0)),
        ("corr", CorrelationFilter(spec.corr_threshold)),
        ("scale", StandardScaler()),
        ("model", model),
    ])


def fit_model(spec: ModelSpec, task: str, X, y, groups=None, tune=False, cv_splits=5):
    """Fit a full pipeline. When tune=True and the model has hyperparameters, choose
    them with season-grouped CV on the training data only. Returns (pipeline, params)."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y)
    pipe = build_pipeline(spec, task)
    grid = spec.grid(task)
    if tune and grid and groups is not None:
        n_splits = min(cv_splits, len(np.unique(groups)))
        if n_splits >= 2:
            scoring = "average_precision" if task == TASK_BINARY else "neg_root_mean_squared_error"
            search = GridSearchCV(pipe, grid, scoring=scoring,
                                  cv=GroupKFold(n_splits=n_splits), n_jobs=1, refit=True)
            search.fit(X, y, groups=np.asarray(groups))
            params = {k.replace("model__", ""): v for k, v in search.best_params_.items()}
            return search.best_estimator_, params
    pipe.fit(X, y)
    return pipe, {}


def predict_scores(pipe: Pipeline, task: str, X) -> np.ndarray:
    """Probability of all-rookie (binary) or predicted vote share (share)."""
    X = np.asarray(X, dtype=float)
    if task == TASK_BINARY:
        return pipe.predict_proba(X)[:, 1]
    return pipe.predict(X)


# --------------------------------------------------------------------------- #
# Saving / loading
# --------------------------------------------------------------------------- #
def bundle_path(models_dir, task, key) -> Path:
    return Path(models_dir) / f"{task}_{key}.joblib"


def save_bundle(models_dir, task, key, pipe, features, params, meta) -> Path:
    path = bundle_path(models_dir, task, key)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "pipeline": pipe,
            "features": list(features),
            "task": task,
            "method": key,
            "label": SPEC_BY_KEY[key].label,
            "params": params,
            "created": datetime.now().isoformat(timespec="seconds"),
            **meta,
        },
        path,
    )
    return path


def load_bundle(models_dir, task, key) -> Optional[dict]:
    path = bundle_path(models_dir, task, key)
    return joblib.load(path) if path.exists() else None


def saved_keys(models_dir, task):
    return [s.key for s in SPECS if bundle_path(models_dir, task, s.key).exists()]
