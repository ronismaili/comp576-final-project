"""Aim 2, exploratory: more feature types and models for the MoCA tasks (user request 2026-11-27).

The pre-specified Aim 2 models (aim2_classify.py) use only the FHNN embeddings. This script asks two questions:
  1. Does the visit-1 PLV connectivity itself (no FHNN) predict MoCA better than the FHNN embeddings?
  2. Do other model types (CPM, Riemannian tangent space, graph metrics, band fusion, ensembles) help?
It is EXPLORATORY. It was written after the Aim 2 results were known. Report it as such.

Tasks (subjects and outer folds are the same as aim2_classify.py: the 71 Aim 2 subjects, fold column of the embeddings):
  current       classify the 1-month class (impaired = MoCA <= 25 = 1). 71 subjects.
  current_reg   regress the 1-month MoCA score, impaired if the prediction is < 25.5; scored against the 1-month class.
  moca6m        regress the 6-month MoCA score, impaired if the prediction is < 25.5. 52 subjects.

Feature sets (label-free, computed once from data/interim/plv_<band>.npy at each subject's visit-1 row):
  edges_<b>     upper-triangle PLV (4005)
  tangent_<b>   PLV + I projected to SPD (eigenvalues clipped); the Riemannian tangent space is fitted INSIDE each
                training fold (log-Euclidean mean of the training subjects as reference), 4095 features
  strength_<b>  node strength = mean PLV of each ROI (90)
  graph_<b>     node strength (90) + weighted clustering (Onnela, 90) + global: mean, SD, clustering, efficiency (4)
  subnet_<b>    mean PLV within and between Baker's 8 subnetworks and the 38 other ROIs (9 blocks -> 45)
  *_ab          alpha and theta concatenated
  fhnn_tan      FHNN tangent features of encoder k (180, as M4); fhnn_rad radii (90). Fold k uses encoder k.
Models (small fixed grids, inner 3-fold CV inside each outer training fold; scoring BA / MAE as aim2_classify.py):
  lr      standardise -> logistic L2 (C 0.001-1, balanced) / ridge (alpha 1-10^4)
  pca_lr  standardise -> PCA {5, 10, 20} -> logistic (C 0.01-1) / ridge (alpha 1-1000)
  svm     standardise -> RBF SVC / SVR (C 0.1-10)
  rf      random forest 500 trees, min_samples_leaf 3 (balanced), no tuning
  cpm     connectome-based predictive modelling: edges with |r| to the target at p < {0.001, 0.01, 0.05} (training
          fold only), score = sum(positive edges) - sum(negative edges), then logistic / linear regression on the score
  ens     soft vote: mean probability (classifier) or mean prediction (regression) of 4 members, each fitted in the fold
  resid   moca6m only: linear regression of the 6-month score on the 1-month MoCA, then ridge on the brain features
          to predict the residual (alpha 10-10^4). Answers: does the brain add to the 1-month MoCA?
Family "new" (--family new, 2026-11-27): classifiers not used before, chosen for small n and many features.
  It was chosen after the base results were known.
  slda    shrinkage LDA (lsqr, Ledoit-Wolf), equal priors                           (classifier only)
  pls     standardise -> PLS {1, 2, 3, 5} components -> logistic (PLS-DA) / PLS regression
  mdm     Riemannian minimum distance to mean: nearest class mean of the log-Euclidean vectors logm_<b>
                                                                                   (classifier only)
  gp      standardise -> Gaussian process, constant * RBF kernel (+ white noise for regression), kernel fitted by
          marginal likelihood
  et      extra trees, 1000 trees, min_samples_leaf 3 (balanced)
  hgb     histogram gradient boosting, depth 2, learning rate 0.05, 200 iterations, l2 1, min_samples_leaf 5
  l1      standardise -> L1 linear SVM (C 0.01-1, balanced) / lasso (alpha 0.01-0.3)
  knn     standardise -> k-NN, cosine distance, k {5, 9, 15}
  gnb     SelectKBest(F test, k {10, 30, 100}) -> Gaussian naive Bayes                (classifier only)
  Classifiers with no class weights (gp, knn, gnb) call a subject impaired when P(impaired) >= the training
  fraction of impaired subjects (PriorThreshold), so they do not call everyone normal.
  The permutation seeds are the same as family "base", so the two null files can be joined for one maxT p.
Family "extra" (--family extra, 2026-11-27, EXPLORATORY): regression models not used before, for the regression
  tasks only (current_reg, moca6m). It was added by the /loop model search after the base and new results were known.
  enet    standardise -> elastic net, alpha {0.03, 0.1, 0.3} x l1_ratio {0.2, 0.5, 0.8}
  kridge  standardise -> kernel ridge, RBF kernel (gamma = 1 / number of features), alpha {0.1, 1, 10}
  bayes   standardise -> Bayesian ridge (priors fitted by evidence maximisation, no grid)
  huber   standardise -> Huber regression (epsilon 1.35), L2 alpha {0.01, 0.1, 1, 10}
  mlp     standardise -> MLP regressor, 1 hidden layer of 16 ReLU units, lbfgs, L2 alpha {0.1, 1, 10}, seed 0
  quant   standardise -> median (quantile 0.5) regression, highs solver, L1 alpha {0.01, 0.1, 1}
  Same folds, inner 3-fold CV (scoring MAE), standardised target, permutation seeds and outputs as family "new".
Statistics: as aim2_classify.py (pooled out-of-fold BA and AUC with 2000 class-stratified bootstrap CIs, sens, spec,
  PPV, NPV, per site). Permutation: n_perm label shuffles WITHIN SITE with the whole pipeline refitted. perm_p is the
  per-model p. maxT_p is the family-wise p over ALL models of the task (the max-statistic method): use maxT_p, because
  this script tests many models.

Usage:  conda run -n vci-fhnn python scripts/aim2_explore.py --task current [--n-perm 200] [--jobs 20]
Output (results/aim2/explore/):
  explore_summary_<task>.csv        aggregate metrics of every model
  explore_predictions_<task>.csv    LOCAL ONLY (subject keys)
  explore_perm_null_<task>.csv      the null BA of every model (large; git-ignored)
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from scipy.sparse.csgraph import shortest_path
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.base import clone
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (ExtraTreesClassifier, ExtraTreesRegressor, HistGradientBoostingClassifier,
                              HistGradientBoostingRegressor, RandomForestClassifier, RandomForestRegressor)
from sklearn.exceptions import ConvergenceWarning
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.gaussian_process import GaussianProcessClassifier, GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
from sklearn.kernel_ridge import KernelRidge
from sklearn.linear_model import (BayesianRidge, ElasticNet, HuberRegressor, Lasso, LinearRegression,
                                  LogisticRegression, QuantileRegressor, Ridge)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import balanced_accuracy_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC, SVR, LinearSVC

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from src.fhnn_data import INTERIM, ROOT, load_config   # noqa: E402
from src.subnetworks import subnetwork_indices          # noqa: E402
from aim2_classify import auc_metrics, class_metrics, score_metrics   # noqa: E402

CUT = 25.5
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", module="sklearn.gaussian_process")


# ----------------------------------------------------------------------------- label-free features
def spd_fix(P: np.ndarray, floor: float = 1e-3) -> np.ndarray:
    """PLV with unit diagonal, projected to SPD by clipping the eigenvalues at floor * mean eigenvalue."""
    A = P.copy()
    np.fill_diagonal(A, 1.0)
    w, V = np.linalg.eigh(A)
    w = np.maximum(w, floor * w.mean())
    return (V * w) @ V.T


def _logm(A):
    w, V = np.linalg.eigh(A)
    return (V * np.log(w)) @ V.T


def _powm(A, p):
    w, V = np.linalg.eigh(A)
    return (V * w ** p) @ V.T


class TangentSpace(BaseEstimator, TransformerMixin):
    """Riemannian tangent space at the log-Euclidean mean of the training matrices (X: n x R*R flattened SPD)."""

    def fit(self, X, y=None):
        R = int(round(np.sqrt(X.shape[1])))
        M = X.reshape(-1, R, R)
        w, V = np.linalg.eigh(np.mean([_logm(m) for m in M], 0))
        self.isqrt_ = (V * np.exp(-0.5 * w)) @ V.T       # ref^{-1/2}, ref = expm(mean log)
        self.R_ = R
        iu = np.triu_indices(R)
        self.iu_ = iu
        self.wt_ = np.where(iu[0] == iu[1], 1.0, np.sqrt(2))
        return self

    def transform(self, X):
        M = X.reshape(-1, self.R_, self.R_)
        return np.stack([_logm(self.isqrt_ @ m @ self.isqrt_)[self.iu_] * self.wt_ for m in M])


def weighted_clustering(W: np.ndarray) -> np.ndarray:
    """Onnela weighted clustering of a complete weighted graph (weights scaled by the max)."""
    n = W.shape[0]
    C = np.cbrt(W / W.max())
    return np.diag(C @ C @ C) / ((n - 1) * (n - 2))


def global_efficiency(W: np.ndarray) -> float:
    D = shortest_path(np.where(W > 0, 1.0 / np.maximum(W, 1e-12), 0), directed=False)
    iu = np.triu_indices(len(W), 1)
    return float(np.mean(1.0 / D[iu]))


def build_features(plv: dict, nets: dict) -> dict:
    """{name: (n, p) array} for every PLV feature set. plv: {band: (n, 90, 90)} with a zero diagonal."""
    R = next(iter(plv.values())).shape[1]
    iu = np.triu_indices(R, 1)
    other = np.setdiff1d(np.arange(R), np.unique(np.concatenate(list(nets.values()))))
    blocks = list(nets.values()) + [other]
    F = {}
    for b, P in plv.items():
        n = len(P)
        F[f"edges_{b}"] = P[:, iu[0], iu[1]]
        spd = np.stack([spd_fix(p) for p in P])
        F[f"tangent_{b}"] = spd.reshape(n, -1)
        iu0 = np.triu_indices(R)
        wt = np.where(iu0[0] == iu0[1], 1.0, np.sqrt(2))
        F[f"logm_{b}"] = np.stack([_logm(s)[iu0] * wt for s in spd])     # log-Euclidean vectors (for mdm)
        strength = P.sum(2) / (R - 1)
        F[f"strength_{b}"] = strength
        clus = np.stack([weighted_clustering(p) for p in P])
        glob = np.stack([[p[iu].mean(), p[iu].std(), c.mean(), global_efficiency(p)] for p, c in zip(P, clus)])
        F[f"graph_{b}"] = np.hstack([strength, clus, glob])
        sub = []
        for i in range(len(blocks)):
            for j in range(i, len(blocks)):
                blk = P[:, blocks[i]][:, :, blocks[j]]
                if i == j:
                    k = len(blocks[i])
                    sub.append(blk.sum((1, 2)) / (k * (k - 1)))    # zero diagonal excluded
                else:
                    sub.append(blk.mean((1, 2)))
        F[f"subnet_{b}"] = np.stack(sub, 1)
    for s in ("edges", "strength", "subnet"):
        F[f"{s}_ab"] = np.hstack([F[f"{s}_alpha"], F[f"{s}_theta"]])
    return F


# ----------------------------------------------------------------------------- models
class CPM(BaseEstimator):
    """Connectome-based predictive modelling (Shen et al. 2017) with a logistic or linear read-out."""

    def __init__(self, p_thr=0.01, clf=True):
        self.p_thr, self.clf = p_thr, clf

    def _score(self, X):
        return X[:, self.pos_].sum(1) - X[:, self.neg_].sum(1)

    def fit(self, X, y):
        n = len(y)
        Xc, yc = X - X.mean(0), y - y.mean()
        r = (Xc * yc[:, None]).sum(0) / (np.sqrt((Xc ** 2).sum(0) * (yc ** 2).sum()) + 1e-12)
        t = r * np.sqrt((n - 2) / np.maximum(1 - r ** 2, 1e-12))
        p = 2 * stats.t.sf(np.abs(t), n - 2)
        sel = p < self.p_thr
        if not sel.any():
            sel = np.abs(r) == np.abs(r).max()
        self.pos_, self.neg_ = sel & (r > 0), sel & (r < 0)
        s = self._score(X)[:, None]
        self.m_ = (LogisticRegression(class_weight="balanced") if self.clf else LinearRegression()).fit(s, y)
        if self.clf:
            self.classes_ = self.m_.classes_
        return self

    def predict(self, X):
        return self.m_.predict(self._score(X)[:, None])

    def decision_function(self, X):
        return self.m_.decision_function(self._score(X)[:, None])

    def predict_proba(self, X):
        return self.m_.predict_proba(self._score(X)[:, None])


class ResidualRidge(BaseEstimator):
    """Column 0 = 1-month MoCA. y ~ a + b * moca1m, then ridge on the other columns predicts the residual."""

    def __init__(self, alpha=100.0):
        self.alpha = alpha

    def fit(self, X, y):
        self.lin_ = LinearRegression().fit(X[:, :1], y)
        res = y - self.lin_.predict(X[:, :1])
        self.rdg_ = Pipeline([("s", StandardScaler()), ("m", Ridge(alpha=self.alpha))]).fit(X[:, 1:], res)
        return self

    def predict(self, X):
        return self.lin_.predict(X[:, :1]) + self.rdg_.predict(X[:, 1:])


class PLSFeat(BaseEstimator, TransformerMixin):
    """PLS x-scores as features (PLSRegression.transform returns a tuple when y is given)."""

    def __init__(self, n_components=2):
        self.n_components = n_components

    def fit(self, X, y):
        self.pls_ = PLSRegression(n_components=self.n_components, scale=False).fit(X, y)
        return self

    def transform(self, X):
        return self.pls_.transform(X)


class MDM(BaseEstimator):
    """Minimum distance to the class mean (log-Euclidean Riemannian MDM when X = logm vectors)."""

    def fit(self, X, y):
        self.classes_ = np.array([0, 1])
        self.c_ = np.stack([X[y == c].mean(0) for c in self.classes_])
        return self

    def decision_function(self, X):
        d = np.sqrt(((X[:, None, :] - self.c_[None]) ** 2).sum(-1))
        return d[:, 0] - d[:, 1]                          # > 0: closer to the impaired mean

    def predict(self, X):
        return (self.decision_function(X) > 0).astype(int)

    def predict_proba(self, X):
        p = 1 / (1 + np.exp(-self.decision_function(X)))
        return np.c_[1 - p, p]


class PriorThreshold(BaseEstimator):
    """Impaired when P(impaired) >= the training fraction of impaired subjects (models with no class weight)."""

    def __init__(self, est=None):
        self.est = est

    def fit(self, X, y):
        self.est_ = clone(self.est).fit(X, y)
        self.thr_ = float(np.mean(y))
        self.classes_ = self.est_.classes_
        return self

    def predict_proba(self, X):
        return self.est_.predict_proba(X)

    def decision_function(self, X):
        return self.predict_proba(X)[:, 1] - self.thr_

    def predict(self, X):
        return (self.decision_function(X) >= 0).astype(int)


def make_new_model(mtype: str, clf: bool):
    """Family "new": (estimator, grid or None), or None when the model has no regression form."""
    S = ("s", StandardScaler())
    LR = LogisticRegression(class_weight="balanced", max_iter=5000)
    if mtype == "slda":
        return (LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto", priors=[0.5, 0.5]), None) if clf else None
    if mtype == "pls":
        if clf:
            return Pipeline([S, ("p", PLSFeat()), ("m", LR)]), {"p__n_components": [1, 2, 3, 5]}
        return Pipeline([S, ("m", PLSRegression(scale=False))]), {"m__n_components": [1, 2, 3, 5]}
    if mtype == "mdm":
        return (MDM(), None) if clf else None
    if mtype == "gp":
        if clf:
            return Pipeline([S, ("m", PriorThreshold(GaussianProcessClassifier(
                ConstantKernel(1.0) * RBF(10.0), random_state=0)))]), None
        return Pipeline([S, ("m", GaussianProcessRegressor(
            ConstantKernel(1.0) * RBF(10.0) + WhiteKernel(1.0), normalize_y=True, random_state=0))]), None
    if mtype == "et":
        return (ExtraTreesClassifier(1000, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=1)
                if clf else ExtraTreesRegressor(1000, min_samples_leaf=3, random_state=0, n_jobs=1)), None
    if mtype == "hgb":
        kw = dict(max_depth=2, learning_rate=0.05, max_iter=200, min_samples_leaf=5, l2_regularization=1.0,
                  early_stopping=False, random_state=0)
        return (HistGradientBoostingClassifier(class_weight="balanced", **kw) if clf
                else HistGradientBoostingRegressor(**kw)), None
    if mtype == "l1":
        if clf:
            return (Pipeline([S, ("m", LinearSVC(penalty="l1", dual=False, class_weight="balanced", max_iter=20000))]),
                    {"m__C": [0.01, 0.1, 1]})
        return Pipeline([S, ("m", Lasso(max_iter=20000))]), {"m__alpha": [0.01, 0.03, 0.1, 0.3]}
    if mtype == "knn":
        if clf:
            return (Pipeline([S, ("m", PriorThreshold(KNeighborsClassifier(metric="cosine")))]),
                    {"m__est__n_neighbors": [5, 9, 15]})
        return Pipeline([S, ("m", KNeighborsRegressor(metric="cosine"))]), {"m__n_neighbors": [5, 9, 15]}
    if mtype == "gnb":
        return (Pipeline([("k", SelectKBest(f_classif)), ("m", PriorThreshold(GaussianNB()))]),
                {"k__k": [10, 30, 100]}) if clf else None
    raise ValueError(mtype)


NEW_TYPES = ("slda", "pls", "mdm", "gp", "et", "hgb", "l1", "knn", "gnb")


def make_extra_model(mtype: str, clf: bool):
    """Family "extra" (exploratory): (estimator, grid or None) for regression; None for classification."""
    if clf:
        return None
    S = ("s", StandardScaler())
    if mtype == "enet":
        return (Pipeline([S, ("m", ElasticNet(max_iter=20000))]),
                {"m__alpha": [0.03, 0.1, 0.3], "m__l1_ratio": [0.2, 0.5, 0.8]})
    if mtype == "kridge":
        return Pipeline([S, ("m", KernelRidge(kernel="rbf"))]), {"m__alpha": [0.1, 1, 10]}
    if mtype == "bayes":
        return Pipeline([S, ("m", BayesianRidge())]), None
    if mtype == "huber":
        return Pipeline([S, ("m", HuberRegressor(epsilon=1.35, max_iter=1000))]), {"m__alpha": [0.01, 0.1, 1, 10]}
    if mtype == "mlp":
        return (Pipeline([S, ("m", MLPRegressor(hidden_layer_sizes=(16,), solver="lbfgs", max_iter=2000,
                                                random_state=0))]), {"m__alpha": [0.1, 1, 10]})
    if mtype == "quant":
        return (Pipeline([S, ("m", QuantileRegressor(quantile=0.5, solver="highs"))]),
                {"m__alpha": [0.01, 0.1, 1]})
    raise ValueError(mtype)


EXTRA_TYPES = ("enet", "kridge", "bayes", "huber", "mlp", "quant")


def make_model(mtype: str, clf: bool):
    """(estimator, grid or None)."""
    if mtype in NEW_TYPES:
        return make_new_model(mtype, clf)
    if mtype in EXTRA_TYPES:
        return make_extra_model(mtype, clf)
    S = ("s", StandardScaler())
    LR = lambda: LogisticRegression(class_weight="balanced", max_iter=5000)   # noqa: E731
    if mtype == "lr":
        return (Pipeline([S, ("m", LR())]), {"m__C": [1e-3, 1e-2, 1e-1, 1]}) if clf else \
               (Pipeline([S, ("m", Ridge())]), {"m__alpha": [1, 10, 100, 1e3, 1e4]})
    if mtype == "tan_lr":
        T = ("t", TangentSpace())
        return (Pipeline([T, S, ("m", LR())]), {"m__C": [1e-3, 1e-2, 1e-1, 1]}) if clf else \
               (Pipeline([T, S, ("m", Ridge())]), {"m__alpha": [1, 10, 100, 1e3, 1e4]})
    if mtype == "pca_lr":
        P = ("p", PCA(random_state=0))
        return (Pipeline([S, P, ("m", LR())]), {"p__n_components": [5, 10, 20], "m__C": [1e-2, 1e-1, 1]}) if clf else \
               (Pipeline([S, P, ("m", Ridge())]), {"p__n_components": [5, 10, 20], "m__alpha": [1, 10, 100, 1e3]})
    if mtype == "svm":
        m = SVC(kernel="rbf", gamma="scale", class_weight="balanced") if clf else SVR(kernel="rbf", gamma="scale")
        return Pipeline([S, ("m", m)]), {"m__C": [0.1, 1, 10]}
    if mtype == "rf":
        return (RandomForestClassifier(500, min_samples_leaf=3, class_weight="balanced", random_state=0, n_jobs=1)
                if clf else RandomForestRegressor(500, min_samples_leaf=3, random_state=0, n_jobs=1)), None
    if mtype == "cpm":
        return CPM(clf=clf), {"p_thr": [1e-3, 1e-2, 5e-2]}
    if mtype == "resid":
        return ResidualRidge(), {"alpha": [10, 100, 1e3, 1e4]}
    raise ValueError(mtype)


ENS_MEMBERS = [("subnet_alpha", "lr"), ("graph_alpha", "rf"), ("subnet_theta", "lr"), ("fhnn_tan", "lr")]


NEW_SPECS = [("subnet_alpha", "slda"), ("graph_alpha", "slda"), ("edges_alpha", "slda"), ("subnet_theta", "slda"),
             ("fhnn_tan", "slda"),
             ("edges_alpha", "pls"), ("edges_theta", "pls"), ("graph_alpha", "pls"), ("fhnn_tan", "pls"),
             ("logm_alpha", "mdm"), ("logm_theta", "mdm"),
             ("subnet_alpha", "gp"), ("graph_alpha", "gp"), ("subnet_theta", "gp"),
             ("graph_alpha", "et"), ("subnet_alpha", "et"), ("fhnn_rad", "et"),
             ("graph_alpha", "hgb"), ("subnet_alpha", "hgb"),
             ("edges_alpha", "l1"), ("graph_alpha", "l1"),
             ("subnet_alpha", "knn"), ("graph_alpha", "knn"),
             ("graph_alpha", "gnb"), ("edges_alpha", "gnb")]


EXTRA_SPECS = [("edges_alpha", "enet"), ("graph_alpha", "enet"), ("subnet_alpha", "enet"), ("fhnn_tan", "enet"),
               ("subnet_alpha", "kridge"), ("graph_alpha", "kridge"), ("fhnn_rad", "kridge"),
               ("edges_alpha", "bayes"), ("graph_alpha", "bayes"), ("subnet_alpha", "bayes"), ("fhnn_tan", "bayes"),
               ("subnet_alpha", "huber"), ("graph_alpha", "huber"),
               ("subnet_alpha", "mlp"), ("graph_alpha", "mlp"),
               ("subnet_alpha", "quant"), ("graph_alpha", "quant")]


def model_specs(task: str, family: str = "base") -> list[tuple[str, str]]:
    """(feature set, model type), in a fixed order chosen before any result of this script."""
    if family == "new":                       # regression tasks: drop the models with no regression form
        return [s for s in NEW_SPECS if task == "current" or make_new_model(s[1], False) is not None]
    if family == "extra":                     # regression tasks only
        return [] if task == "current" else list(EXTRA_SPECS)
    s = [("fhnn_tan", "lr"), ("fhnn_rad", "rf"),                                    # FHNN anchors (as M4, M1)
         ("edges_alpha", "lr"), ("edges_alpha", "pca_lr"), ("edges_alpha", "cpm"),
         ("edges_theta", "lr"), ("edges_theta", "cpm"), ("edges_ab", "lr"),
         ("tangent_alpha", "tan_lr"), ("tangent_theta", "tan_lr"),
         ("strength_alpha", "lr"), ("strength_alpha", "svm"), ("strength_alpha", "rf"), ("strength_theta", "lr"),
         ("strength_ab", "lr"),
         ("graph_alpha", "lr"), ("graph_alpha", "rf"), ("graph_theta", "lr"),
         ("subnet_alpha", "lr"), ("subnet_alpha", "svm"), ("subnet_alpha", "rf"), ("subnet_theta", "lr"),
         ("subnet_theta", "rf"), ("subnet_ab", "lr"),
         ("fhnn_rad+subnet_alpha", "lr"),
         ("ens", "ens")]
    if task == "moca6m":
        s += [("subnet_alpha", "resid"), ("strength_alpha", "resid"), ("fhnn_tan", "resid"), ("subnet_ab", "resid")]
    return s


# ----------------------------------------------------------------------------- one fold
def get_X(fs: str, k: int, F: dict, E: dict) -> np.ndarray:
    if fs == "fhnn_tan":
        return E["tangent"][k]
    if fs == "fhnn_rad":
        return E["radii"][k]
    if "+" in fs:
        return np.hstack([get_X(p, k, F, E) for p in fs.split("+")])
    return F[fs]


def fit_one(fs, mtype, clf, k, tr, te, y, F, E, m1):
    """(prediction, score higher = impaired, probability of impaired or None) for the test rows."""
    if mtype == "ens":
        outs = [fit_one(f, m, clf, k, tr, te, y, F, E, m1) for f, m in ENS_MEMBERS]
        if clf:
            p = np.mean([o[2] for o in outs], 0)
            return (p >= 0.5).astype(int), p, p
        pred = np.mean([o[0] for o in outs], 0)
        return pred, -pred, None
    X = get_X(fs, k, F, E)
    if mtype == "resid":
        X = np.hstack([m1[:, None], X])
    ytr = y[tr].astype(float)
    if not clf:
        mu, sd = ytr.mean(), ytr.std() or 1.0
        ytr = (ytr - mu) / sd
    est, grid = make_model(mtype, clf)
    if grid:
        inner = StratifiedKFold(3, shuffle=True, random_state=0) if clf else KFold(3, shuffle=True, random_state=0)
        est = GridSearchCV(est, grid, cv=inner, scoring="balanced_accuracy" if clf else "neg_mean_absolute_error")
    est.fit(X[tr], ytr.astype(int) if clf else ytr)
    if clf:
        pred = est.predict(X[te])
        prob = est.predict_proba(X[te])[:, 1] if hasattr(est, "predict_proba") else None   # SVC: no probability
        bm = est.best_estimator_ if grid else est
        score = bm.decision_function(X[te]) if hasattr(bm, "decision_function") else prob
        return pred, score, prob
    pred = est.predict(X[te]) * sd + mu
    return pred, -pred, None


def run_cv(fs, mtype, clf, folds, y, F, E, m1):
    pred, score = np.zeros(len(y)), np.zeros(len(y))
    for k in sorted(set(folds)):
        te, tr = np.where(folds == k)[0], np.where(folds != k)[0]
        pred[te], score[te], _ = fit_one(fs, mtype, clf, k - 1, tr, te, y, F, E, m1)
    return pred, score


def to_class(clf, pred):
    return pred.astype(int) if clf else (pred < CUT).astype(int)


def perm_once(seed, specs, clf, folds, y, sites, F, E, m1):
    rng = np.random.default_rng(seed)
    yp = y.copy()
    for s in np.unique(sites):
        i = np.where(sites == s)[0]
        yp[i] = y[rng.permutation(i)]
    ypc = to_class(clf, yp) if clf else (yp < 26).astype(int)
    out = {}
    for fs, mt in specs:
        p, _ = run_cv(fs, mt, clf, folds, yp, F, E, m1)
        out[f"{fs}|{mt}"] = balanced_accuracy_score(ypc, to_class(clf, p))
    return out


# ----------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--task", choices=["current", "current_reg", "moca6m"], required=True)
    ap.add_argument("--n-perm", type=int, default=200)
    ap.add_argument("--jobs", type=int, default=-1)
    ap.add_argument("--family", choices=["base", "new", "extra"], default="base")
    ap.add_argument("--only", nargs="*", default=None, help="run only specs whose 'features|model' contains a string")
    a = ap.parse_args()
    t0 = time.time()
    load_config()

    Ea = np.load(INTERIM / "aim2_embeddings_alpha.npz", allow_pickle=True)
    Et = np.load(INTERIM / "aim2_embeddings_theta.npz", allow_pickle=True)
    assert (Ea["subject_key"] == Et["subject_key"]).all() and (Ea["fold"] == Et["fold"]).all()
    lab = pd.read_csv(ROOT / "data" / "labels" / "labels.csv")
    L = pd.DataFrame({"subject_key": Ea["subject_key"], "site": Ea["site"], "fold": Ea["fold"]}).merge(
        lab[["subject_key", "moca_1m", "moca_6m"]], on="subject_key", how="left")
    keep = (L.moca_6m.notna() if a.task == "moca6m" else L.moca_1m.notna()).values
    idx = np.where(keep)[0]
    L = L.iloc[idx].reset_index(drop=True)
    rows = Ea["row"][idx]

    nets = subnetwork_indices(INTERIM / "roi_labels.txt")
    plv = {b: np.load(INTERIM / f"plv_{b}.npy")[rows] for b in ("alpha", "theta")}
    F = build_features(plv, nets)
    E = {"tangent": Ea["tangent"][:, idx], "radii": Ea["radii"][:, idx]}
    print("features: " + ", ".join(f"{k} {v.shape[1]}" for k, v in F.items()), flush=True)

    clf = a.task == "current"
    folds, sites = L.fold.values.astype(int), L.site.values.astype(str)
    m1 = L.moca_1m.values.astype(float)
    if a.task == "current":
        y = (m1 < 26).astype(int)
        yc = y
    elif a.task == "current_reg":
        y, yc = m1.copy(), (m1 < 26).astype(int)
    else:
        y = L.moca_6m.values.astype(float)
        yc = (y < 26).astype(int)
    print(f"task {a.task}: n = {len(y)}, impaired {int(yc.sum())}", flush=True)

    specs = model_specs(a.task, a.family)
    if not specs:
        sys.exit(f"family {a.family} has no models for task {a.task}")
    if a.only:
        specs = [s for s in specs if any(o in f"{s[0]}|{s[1]}" for o in a.only)]

    res, preds = [], {}
    for fs, mt in specs:
        t1 = time.time()
        p, s = run_cv(fs, mt, clf, folds, y, F, E, m1)
        name = f"{fs}|{mt}"
        preds[name] = (p, s)
        r = {"model": name, "features": fs, "estimator": mt,
             **class_metrics(yc, to_class(clf, p), folds, sites), **auc_metrics(yc, s)}
        if not clf:
            r.update(score_metrics(y, p, yc))
        res.append(r)
        print(f"  {name:34s} BA {r['balanced_accuracy']:.3f} [{r['ba_ci_lo']:.3f}, {r['ba_ci_hi']:.3f}]  "
              f"AUC {r['auc']:.3f} [{r['auc_ci_lo']:.3f}, {r['auc_ci_hi']:.3f}]"
              + (f"  MAE {r['mae']:.2f} R2 {r['r2']:.2f}" if not clf else "") + f"  ({time.time() - t1:.0f}s)", flush=True)

    if a.task == "moca6m" and a.family == "base":            # the same reference as aim2_classify.py
        lr = np.zeros(len(y))
        for k in sorted(set(folds)):
            te, tr = folds == k, folds != k
            lr[te] = LinearRegression().fit(m1[tr, None], y[tr]).predict(m1[te, None])
        res.append({"model": "ref_linreg_1m_moca", "features": "moca_1m", "estimator": "linreg",
                    **class_metrics(yc, to_class(False, lr), folds, sites), **auc_metrics(yc, -lr),
                    **score_metrics(y, lr, yc)})

    if a.n_perm:
        cores = os.cpu_count() if a.jobs == -1 else a.jobs
        print(f"permutations: {a.n_perm} on {cores} workers ...", flush=True)
        null = pd.DataFrame(Parallel(n_jobs=cores)(delayed(perm_once)(20_000 + i, specs, clf, folds, y, sites, F, E, m1)
                                                   for i in range(a.n_perm)))
        mx = null.max(1).values
        for r in res:
            if r["model"] in null:
                ba = r["balanced_accuracy"]
                r["perm_p"] = float((1 + (null[r["model"]] >= ba).sum()) / (1 + len(null)))
                r["maxT_p"] = float((1 + (mx >= ba).sum()) / (1 + len(null)))
                r["null_ba_95"] = float(null[r["model"]].quantile(0.95))

    out = ROOT / "results" / "aim2" / "explore"
    out.mkdir(parents=True, exist_ok=True)
    tag = a.task + ("" if a.family == "base" else f"_{a.family}") +("_" + "_".join(a.only) if a.only else "")
    sm = pd.DataFrame(res)
    sm.insert(0, "task", a.task)
    sm.to_csv(out / f"explore_summary_{tag}.csv", index=False)
    if a.n_perm:
        null.to_csv(out / f"explore_perm_null_{tag}.csv", index=False)
    pr = L[["subject_key", "site", "fold"]].copy()
    pr["true_class_impaired"] = yc
    for name, (p, s) in preds.items():
        pr[f"pred_{name}"], pr[f"score_{name}"] = p, s
    pr.to_csv(out / f"explore_predictions_{tag}.csv", index=False)          # LOCAL ONLY

    cols = ["model", "balanced_accuracy", "ba_ci_lo", "ba_ci_hi", "auc", "auc_ci_lo", "auc_ci_hi",
            "sensitivity", "specificity", "perm_p", "maxT_p", "mae", "r2"]
    pd.set_option("display.width", 250)
    print("\n" + sm.sort_values("balanced_accuracy", ascending=False)[[c for c in cols if c in sm]]
          .round(3).to_string(index=False))
    (out / f"explore_run_{tag}.json").write_text(json.dumps(
        {"task": a.task, "family": a.family, "n_perm": a.n_perm, "specs": [f"{f}|{m}" for f, m in specs],
         "ensemble_members": [f"{f}|{m}" for f, m in ENS_MEMBERS], "minutes": round((time.time() - t0) / 60, 2)},
        indent=2), encoding="utf-8")
    print(f"\nminutes {(time.time() - t0) / 60:.1f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
